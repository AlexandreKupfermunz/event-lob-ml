"""Tests of the tokenizer on a small session made by hand.

A message is (ts, symbol, action, side, price, size, order_id, is_last, distance, new_distance,
orders_ahead, nq_state_row, es_state_row). Its event_index is its rank inside its market.
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.events.merged_schema import NO_VALUE, SIDE_CODES, build_schema
from src.tokenizer import groups, message_fields
from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES, NONE_ID, SESSION_START
from src.tokenizer.raw_fields import iterate_fields
from src.tokenizer.session_data import SessionData
from src.tokenizer.token_file import add_start_time, find_market_rows, open_session, write_session
from src.tokenizer.token_run import count_ids, encode_session
from src.tokenizer.vocabulary import VocabularyBuilder, save_vocabulary, vocabulary_fingerprint

SMALLER = message_fields.SMALLER
SAME = message_fields.SAME
LARGER = message_fields.LARGER
OPEN_NS = 1_000
NONE = None

# NQ starts with a bid of 100 and an ask of 102. The buy of 3 contracts empties the ask at 102.
MESSAGES = [
    (1_000, "NQH5", "A", "B", 100, 2, 1, True, NONE, NONE, 0, -1, -1),
    (1_010, "NQH5", "A", "A", 102, 5, 2, True, NONE, NONE, 0, 0, -1),
    (1_015, "ESH5", "A", "B", 50, 4, 1, True, NONE, NONE, 0, 1, -1),       # same order_id as in NQ
    (1_020, "NQH5", "T", "B", 102, 3, 9, False, NONE, NONE, NONE, 1, 0),
    (1_020, "NQH5", "F", "A", 102, 3, 2, False, 0, NONE, 0, 1, 0),
    (1_025, "ESH5", "A", "A", 51, 1, 3, True, NONE, NONE, 0, 1, 0),
    (1_030, "NQH5", "M", "A", 104, 2, 2, True, 0, 2, 0, 1, 1),             # 2 left after the fill
    (1_040, "NQH5", "M", "A", 104, 6, 2, True, 0, 0, 0, 2, 1),
    (1_050, "NQH5", "N", "N", NONE, 0, 0, True, NONE, NONE, NONE, 3, 1),
]
# (event_index, best bid, bid size, best ask, ask size). A size of 0 = empty side.
NQ_STATES = [(0, 100, 2, 0, 0), (1, 100, 2, 102, 5), (4, 100, 2, 104, 2), (5, 100, 2, 104, 6)]
ES_STATES = [(0, 50, 4, 0, 0), (1, 50, 4, 51, 1)]
COLUMNS = ["ts_recv_ns", "symbol", "action", "side", "price_ticks", "size", "order_id", "is_last_in_event",
           "distance_ticks", "new_distance_ticks", "orders_ahead", "nq_state_row", "es_state_row"]

CONFIG = {
    "version": "test",
    "training_sessions": ["day"],
    "min_group_share": 0.0,
    "markets": [{"name": "NQ"}, {"name": "ES"}],
    "candidate_bounds": {
        "distance": {"bounds": [-1, 0, 1]},
        "new_distance": {"bounds": [-1, 0, 1]},
        "size": {"per_market": True, "bounds": [1, 2, 5]},
        "gap_ns": {"bounds": [0, 5, 10]},
        "market_gap_ns": {"bounds": [0, 5, 10]},
        "order_age_ns": {"bounds": [0, 5, 10]},
        "orders_ahead": {"per_market": True, "bounds": [0, 1]},
        "spread": {"per_market": True, "bounds": [1, 2, 3]},
        "best_bid_size": {"per_market": True, "pooled": "best_size", "bounds": [1, 2]},
        "best_ask_size": {"per_market": True, "pooled": "best_size", "bounds": [1, 2]},
        "imbalance": {"symmetric": True, "bounds": [100, 500]},
        "mid_move": {"per_market": True, "symmetric": True, "bounds": [0, 1]},
        "minute_of_session": {"bounds": [-1, 29]},
    },
}


def write_states(path, states):
    """Writes a small `book_state` file: only the first level has orders."""
    rows = []
    for event_index, bid, bid_size, ask, ask_size in states:
        row = {"event_index": event_index}
        for level in range(5):
            row["bid_price_" + str(level)] = 0
            row["bid_size_" + str(level)] = 0
            row["ask_price_" + str(level)] = 0
            row["ask_size_" + str(level)] = 0
        row.update({"bid_price_0": bid, "bid_size_0": bid_size, "ask_price_0": ask, "ask_size_0": ask_size})
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), path)


def write_example(folder, messages=MESSAGES, nq_states=NQ_STATES, es_states=ES_STATES):
    """Writes the files of the small session and opens it."""
    next_index = {"NQH5": 0, "ESH5": 0}
    rows = []
    for message in messages:
        row = dict(zip(COLUMNS, message))
        row["event_index"] = next_index[row["symbol"]]
        row["ts_event_ns"] = row["ts_recv_ns"] - 1
        row["contracts_ahead"] = None
        next_index[row["symbol"]] = row["event_index"] + 1
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows, schema=build_schema(["nq", "es"])), folder / "merged.parquet")
    write_states(folder / "nq.parquet", nq_states)
    write_states(folder / "es.parquet", es_states)
    return SessionData(folder / "merged.parquet", [folder / "nq.parquet", folder / "es.parquet"],
                       ["NQH5", "ESH5"], ["nq", "es"], OPEN_NS)


def read_raw(session):
    """Raw values of every field, None = no value."""
    result = {}
    for field, values in iterate_fields(session):
        result[field] = [None if value == NO_VALUE else int(value) for value in values]
    return result


def build_example_vocabulary(session):
    """Vocabulary fitted on the small session."""
    builder = VocabularyBuilder(CONFIG)
    builder.add_messages(session.market)
    for field, values in iterate_fields(session):
        builder.add_field(field, values, session.market)
    return builder.build()


def test_mirror_bounds_gives_two_equal_sides():
    """[0, 1] gives the groups: up to -2, -1, 0, 1, 2 and more."""
    bounds = groups.mirror_bounds([0, 1])
    assert bounds == [-2, -1, 0, 1]
    assert groups.find_groups(bounds, np.array([-9, -2, -1, 0, 1, 2, 9])).tolist() == [0, 0, 1, 2, 3, 4, 4]


def test_small_groups_are_merged_with_the_smaller_neighbour():
    """The group of 3 joins the group of 20, not the one of 50."""
    assert groups.merge_small_groups([0, 1, 2], [50, 3, 20, 40], 10) == [0, 2]
    assert groups.merge_small_groups([0, 1, 2], [50, 30, 20, 4], 10) == [0, 1]
    assert groups.merge_small_groups([0, 1], [1, 1, 1], 100) == []


def test_mirrored_merging_looks_at_the_two_sides():
    """Absolute values 0, 1, 2 and more. The last ones have 4 + 1 values: fewer than 2 x 3."""
    assert groups.merge_mirrored_groups([0, 1], [4, 10, 50, 10, 1], 3) == [0]
    assert groups.merge_mirrored_groups([0, 1], [4, 10, 50, 10, 2], 3) == [0, 1]


def test_distance_of_a_trade():
    """Buy above the best ask, sell below the best bid, no side, no book."""
    side = np.array([SIDE_CODES["B"], SIDE_CODES["A"], SIDE_CODES["N"], SIDE_CODES["B"]])
    price = np.array([105, 98, 100, 100])
    best_bid = np.array([100, 100, 100, 100])
    best_ask = np.array([103, 103, 103, NO_VALUE])
    distance = message_fields.compute_trade_distance(side, price, best_bid, best_ask)
    assert distance.tolist() == [2, 2, NO_VALUE, NO_VALUE]


def test_message_fields(tmp_path):
    """Times, orders and sizes of the small session."""
    raw = read_raw(write_example(tmp_path))
    assert raw["market"] == [0, 0, 1, 0, 0, 1, 0, 0, 0]
    assert raw["side"] == [1, 0, 1, 1, 0, 0, 0, 0, None]
    assert raw["size"] == [2, 5, 4, 3, 3, 1, 2, 6, None]
    assert raw["gap_ns"] == [None, 10, 5, 5, 0, 5, 5, 10, 10]
    assert raw["market_gap_ns"] == [None, 10, None, 10, 0, 10, 10, 10, 10]
    assert raw["distance"] == [None, None, None, 0, 0, None, 0, 0, None]
    assert raw["new_distance"] == [None, None, None, None, None, None, 2, 0, None]


def test_order_1_of_es_is_not_order_1_of_nq(tmp_path):
    """The same order_id in the two markets is not the same order."""
    raw = read_raw(write_example(tmp_path))
    assert raw["order_age_ns"] == [None, None, None, None, 10, None, 10, 10, None]


def test_size_change_uses_the_size_left_after_the_fills(tmp_path):
    """Order 2: 5 contracts, 3 are filled, so an M of 2 is the same size. Then 6 is larger."""
    raw = read_raw(write_example(tmp_path))
    assert raw["size_change"] == [None, None, None, None, None, None, SAME, LARGER, None]


def test_size_change_after_a_reload(tmp_path):
    """An iceberg that shows 5 again after 3 fills is larger than what was left. Then 4 is smaller."""
    messages = list(MESSAGES)
    messages[6] = messages[6][:5] + (5,) + messages[6][6:]
    messages[7] = messages[7][:5] + (4,) + messages[7][6:]
    raw = read_raw(write_example(tmp_path, messages))
    assert raw["size_change"][6:8] == [LARGER, SMALLER]


def test_book_is_the_one_after_the_message(tmp_path):
    """The T and the F are in the middle of an event: they keep the old book. The M closes the event."""
    raw = read_raw(write_example(tmp_path))
    assert raw["spread"] == [None, 2, None, 2, 2, 1, 4, 4, 4]
    assert raw["best_ask_size"] == [None, 5, None, 5, 5, 1, 2, 6, 6]
    assert raw["mid_move"] == [None, None, None, 0, 0, None, 2, 0, 0]
    assert raw["imbalance"] == [1000, -429, 1000, -429, -429, 600, 0, -500, -500]


def test_crossed_book_has_no_spread(tmp_path):
    """Before the open, the best bid can be above the best ask."""
    states = [(0, 100, 2, 0, 0), (1, 103, 2, 102, 5), (4, 100, 2, 104, 2), (5, 100, 2, 104, 6)]
    raw = read_raw(write_example(tmp_path, nq_states=states))
    assert raw["spread"][1] is None


def test_the_future_does_not_change_the_past(tmp_path):
    """Files cut after each message give the same first tokens, also in the middle of an event."""
    session = write_example(tmp_path)
    vocabulary = build_example_vocabulary(session)
    tokens = encode_session(session, vocabulary)
    for count in range(3, len(MESSAGES)):
        messages = MESSAGES[:count]
        nq_count = sum(1 for message in messages if message[1] == "NQH5")
        es_count = count - nq_count
        nq_states = [state for state in NQ_STATES if state[0] < nq_count]
        es_states = [state for state in ES_STATES if state[0] < es_count]
        cut_session = write_example(tmp_path, messages, nq_states, es_states)
        assert np.array_equal(encode_session(cut_session, vocabulary), tokens[:count + 1])


def test_each_market_has_its_own_numbers(tmp_path):
    """A size of 1 has not the same number in NQ and in ES. A distance of 0 has the same one."""
    vocabulary = build_example_vocabulary(write_example(tmp_path))
    market = np.array([0, 1])
    sizes = vocabulary.encode("size", np.array([1, 1]), market)
    distances = vocabulary.encode("distance", np.array([0, 0]), market)
    assert sizes[0] != sizes[1]
    assert distances[0] == distances[1]
    assert vocabulary.describe_id("size", int(sizes[1])) == ("ES", None, 1)


def test_a_value_never_seen_has_a_number(tmp_path):
    """The last group is open. A missing value gives 1."""
    vocabulary = build_example_vocabulary(write_example(tmp_path))
    ids = vocabulary.encode("size", np.array([1_000_000, NO_VALUE]), np.array([0, 0]))
    assert vocabulary.describe_id("size", int(ids[0])) == ("NQ", 6, None)
    assert ids[1] == NONE_ID


def test_a_version_is_never_replaced(tmp_path):
    """The same content is accepted, another one is refused."""
    vocabulary = build_example_vocabulary(write_example(tmp_path))
    path = tmp_path / "vocabulary.json"
    save_vocabulary(vocabulary, path)
    save_vocabulary(vocabulary, path)
    vocabulary.content["min_group_share"] = 0.5
    with pytest.raises(ValueError):
        save_vocabulary(vocabulary, path)


def test_files_and_nq_alone(tmp_path):
    """Written and read again. In the NQ rows, `market_gap_ns` is the time since the row before."""
    session = write_example(tmp_path)
    vocabulary = build_example_vocabulary(session)
    path = tmp_path / "vocabulary.json"
    save_vocabulary(vocabulary, path)
    tokens = encode_session(session, vocabulary)
    metadata = {"vocabulary_sha256": vocabulary_fingerprint(path)}
    write_session(tmp_path / "tokens", "day", tokens, add_start_time(session.read("ts_recv_ns")), metadata)
    read_tokens, times = open_session(tmp_path / "tokens", "day", path)
    assert np.array_equal(read_tokens, tokens)
    assert read_tokens.shape == (len(MESSAGES) + 1, len(FIELD_NAMES))
    assert read_tokens[0, FIELD_COLUMNS["action"]] == vocabulary.category_id("action", SESSION_START)

    rows = find_market_rows(read_tokens, vocabulary, "NQ")
    assert rows.tolist() == [0, 1, 2, 4, 5, 7, 8, 9]
    gaps = np.diff(times[rows[1:]])
    expected = vocabulary.encode("market_gap_ns", gaps, np.zeros(len(gaps), dtype=np.int64))
    assert np.array_equal(read_tokens[rows[2:], FIELD_COLUMNS["market_gap_ns"]], expected)


def test_tokens_of_another_vocabulary_are_refused(tmp_path):
    """The numbers have no meaning with another vocabulary."""
    session = write_example(tmp_path)
    vocabulary = build_example_vocabulary(session)
    path = tmp_path / "vocabulary.json"
    save_vocabulary(vocabulary, path)
    write_session(tmp_path / "tokens", "day", encode_session(session, vocabulary),
                  add_start_time(session.read("ts_recv_ns")), {"vocabulary_sha256": "another one"})
    with pytest.raises(ValueError):
        open_session(tmp_path / "tokens", "day", path)


def test_counts_by_market(tmp_path):
    """The special token is not counted."""
    session = write_example(tmp_path)
    vocabulary = build_example_vocabulary(session)
    counts = count_ids(encode_session(session, vocabulary), session.market.astype(np.int64), vocabulary)
    assert counts["action"].sum(axis=1).tolist() == [7, 2]
    assert counts["action"][:, vocabulary.category_id("action", SESSION_START)].tolist() == [0, 0]
