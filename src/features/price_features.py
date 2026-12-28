"""New features of phase 9 for NQ: the last 10 seconds, and the 10 levels of the book.

All of them are known at the decision. One file per session, with the same decisions as the feature file.
- last 10 seconds: number of messages, range and volatility of the mid price (from its value at each second)
- levels: for each level, difference and sum of the two sides, for the sizes, the numbers of orders and the
  distances to the best price. In logarithm, so 1 against 2 counts as much as 50 against 100.
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND
from src.features.feature_sets import LEVEL_NAMES
from src.tokenizer.book_file import LEVEL_COUNT, SessionBook
from src.tokenizer.token_file import open_session
from src.tokenizer.vocabulary import load_vocabulary
from src.training.price_days import session_file
from src.training.stream_rows import StreamRows

PAST_SECONDS = 10
LEVEL_GROUPS = ["size", "count", "distance"]
LARGEST_DIFFERENCE = 1e-6


def compute_levels(book):
    """book: [decision, 60] of the book files. Returns name -> values."""
    logs = np.log1p(book.astype(np.float32))
    features = {}
    for place, group in enumerate(LEVEL_GROUPS):
        for level in range(LEVEL_COUNT):
            bid = logs[:, 2 * place * LEVEL_COUNT + level]
            ask = logs[:, (2 * place + 1) * LEVEL_COUNT + level]
            features["level_{}_gap_{}".format(group, level)] = bid - ask
            features["level_{}_sum_{}".format(group, level)] = bid + ask
    return {name: features[name] for name in LEVEL_NAMES}


def compute_past_moves(mid_ticks):
    """Range and volatility of the mid during the last 10 seconds, in ticks. mid_ticks: one value per second."""
    values = np.full((len(mid_ticks), PAST_SECONDS + 1), np.nan)
    for seconds in range(PAST_SECONDS + 1):
        values[seconds:, seconds] = mid_ticks[:len(mid_ticks) - seconds]
    moves = np.diff(values, axis=1)
    return {"past_range_ticks": values.max(axis=1) - values.min(axis=1),
            "past_volatility_ticks": np.sqrt(np.sum(moves ** 2, axis=1))}


def count_past_messages(message_times, times_ns):
    """Logarithm of the number of messages in the last 10 seconds, the decision included."""
    ends = np.searchsorted(message_times, times_ns, side="right")
    starts = np.searchsorted(message_times, times_ns - PAST_SECONDS * NANOSECONDS_PER_SECOND, side="right")
    return np.log1p(ends - starts)


def check_with_features(book, columns):
    """The best sizes of the two files must give the same imbalance."""
    bid = book[:, 0].astype(np.float64)
    ask = book[:, LEVEL_COUNT].astype(np.float64)
    is_exact = (bid + ask > 0) & (bid < 255) & (ask < 255) & np.isfinite(columns["own_size_imbalance_1"])
    difference = (bid[is_exact] - ask[is_exact]) / (bid[is_exact] + ask[is_exact])
    if np.max(np.abs(difference - columns["own_size_imbalance_1"][is_exact]), initial=0) > LARGEST_DIFFERENCE:
        raise ValueError("The books and the features do not agree")


def compute_session(config, session_name, root):
    """Every new feature of one session."""
    table = pq.read_table(session_file(config, "features_dir", session_name, root),
                          columns=["decision_ts_ns", "mid_ticks", "own_size_imbalance_1"])
    columns = {name: table[name].to_numpy() for name in table.column_names}
    times_ns = columns["decision_ts_ns"]
    if np.any(np.diff(times_ns) != NANOSECONDS_PER_SECOND):
        raise ValueError("There is not one decision per second: " + session_name)
    vocabulary_path = root / config["vocabulary_path"]
    tokens, token_times = open_session(root / config["tokens_dir"], session_name, vocabulary_path)
    message_rows = StreamRows(tokens, load_vocabulary(vocabulary_path), config["stream"]).read_all()
    message_times = np.asarray(token_times)[message_rows]
    state_times = pq.read_table(session_file(config, "states_dir", session_name, root),
                                columns=["ts_recv_ns"])["ts_recv_ns"].to_numpy()
    book_file = SessionBook(root / config["books_dir"], session_name, config["stream"], len(tokens))
    # Row 0 of the book file = no book yet. So the state of row r is in row r + 1.
    book = np.asarray(book_file.states[np.searchsorted(state_times, times_ns, side="right")])
    check_with_features(book, columns)
    result = {"decision_ts_ns": times_ns, "past_messages": count_past_messages(message_times, times_ns)}
    result.update(compute_past_moves(columns["mid_ticks"]))
    result.update(compute_levels(book))
    return result


def write_session(config, session_name, root):
    """Writes the file of a session if it does not exist. Returns True if it was written."""
    path = session_file(config, "price_features_dir", session_name, root)
    if path.exists():
        return False
    columns = compute_session(config, session_name, root)
    arrays = {name: pa.array(values.astype(np.float32)) for name, values in columns.items() if name != "decision_ts_ns"}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name("partial_" + path.name)
    pq.write_table(pa.table({"decision_ts_ns": pa.array(columns["decision_ts_ns"]), **arrays}), temporary_path,
                   compression="zstd")
    temporary_path.replace(path)
    return True


def add_price_features(rows, path):
    """Adds the new features to DecisionRows. The moves are divided by the barrier, as the other ones."""
    table = pq.read_table(path)
    feature_times = table["decision_ts_ns"].to_numpy()
    places = np.searchsorted(feature_times, rows.times_ns)
    if not np.array_equal(feature_times[places], rows.times_ns):
        raise ValueError("A decision has no new features in " + str(path))
    barrier_ticks = rows.features["barrier_ticks"]
    rows.features["own_past_messages"] = table["past_messages"].to_numpy()[places]
    rows.features["own_past_range"] = table["past_range_ticks"].to_numpy()[places] / barrier_ticks
    rows.features["own_past_volatility"] = table["past_volatility_ticks"].to_numpy()[places] / barrier_ticks
    for name in LEVEL_NAMES:
        rows.features["own_" + name] = table[name].to_numpy()[places]
    return rows
