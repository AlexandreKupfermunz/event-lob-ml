"""Computes the features of each session, and writes one file per session.

One row per second, for all the seconds of the session. The barrier is not in the file: it depends
on the horizon and on the round. `feature_sets.add_barrier_features` adds it.
"""

import datetime
import json
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND, build_session
from src.calendars.macro_calendar import load_major_times, minutes_since_release, minutes_to_release
from src.events.merged_file import verify_state_files
from src.features.market_data import load_market
from src.features.window_features import book_features, fast_features, find_fast_starts, slow_features


def market_features(market, starts, is_known, times_ns, open_ns):
    """All the features of one market. `starts` always comes from the target market."""
    features = {"spread_ticks": market.quotes.sample(times_ns)[1]}
    features.update(book_features(market, times_ns))
    features.update(fast_features(market, starts, is_known, times_ns))
    features.update(slow_features(market, times_ns, open_ns))
    return features


def base_features(market, times_ns, open_ns, release_times):
    """What does not describe the order flow."""
    mids, spreads = market.quotes.sample(times_ns)
    return {
        "mid_ticks": mids,                   # only used to divide the moves, never as a feature
        "minutes_since_open": (times_ns - open_ns) / (60 * NANOSECONDS_PER_SECOND),
        "minutes_to_release": minutes_to_release(times_ns, release_times),
        "minutes_since_release": minutes_since_release(times_ns, release_times),
        "spread_ticks": spreads,
    }


def compute_session(load_target, load_other, session, release_times, message_count, interval_seconds):
    """Features of one session: name -> values.

    load_target, load_other: functions that load a market. The first market leaves the memory
    before the second one arrives.
    """
    times_ns = np.arange(session.open_ns, session.close_ns, interval_seconds * NANOSECONDS_PER_SECOND)
    market = load_target()
    starts, is_known = find_fast_starts(market.message_ts_ns, times_ns, message_count)
    columns = {"decision_ts_ns": times_ns}
    columns.update(base_features(market, times_ns, session.open_ns, release_times))
    for name, values in market_features(market, starts, is_known, times_ns, session.open_ns).items():
        columns["own_" + name] = values
    del market
    market = load_other()
    for name, values in market_features(market, starts, is_known, times_ns, session.open_ns).items():
        columns["other_" + name] = values
    return columns


def write_features(path, columns, metadata):
    """Writes the file of one session. The name is temporary until it is complete."""
    final_path = pathlib.Path(path)
    temporary_path = pathlib.Path(str(path) + ".partial")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, values in columns.items():
        if name == "decision_ts_ns":
            arrays[name] = pa.array(values)
        elif name == "mid_ticks":
            arrays[name] = pa.array(values, pa.float64())
        else:
            arrays[name] = pa.array(values.astype(np.float32))
    table = pa.table(arrays).replace_schema_metadata({key: str(value) for key, value in metadata.items()})
    pq.write_table(table, temporary_path, compression="zstd")
    temporary_path.replace(final_path)


def run_session(config, session_name, root):
    """Computes and writes one session. Returns its columns."""
    merged_path = root / config["merged_dir"] / (session_name + ".parquet")
    symbol_codes = {symbol: number for number, symbol in enumerate(config["merged_names"])}
    state_paths = {}
    loaders = []
    for role in ["target", "other"]:
        market = config[role]
        state_path = root / market["state_dir"] / (session_name + ".parquet")
        state_paths[config["merged_names"][market["symbol"]]] = state_path
        loaders.append(build_loader(merged_path, state_path, market["symbol"], symbol_codes, config["block_rows"]))
    verify_state_files(merged_path, state_paths)
    session_date = datetime.date.fromisoformat(session_name)
    columns = compute_session(
        loaders[0], loaders[1], build_session(session_date),
        load_major_times(root / config["calendar_path"], session_date), config["fast_messages"],
        config["decision_interval_seconds"],
    )
    metadata = {
        "session_date": session_name,
        "target": config["target"]["symbol"],
        "other": config["other"]["symbol"],
        "fast_messages": config["fast_messages"],
        "merged_state_files": json.dumps({name: str(path.name) for name, path in state_paths.items()}),
    }
    write_features(root / config["output_dir"] / (session_name + ".parquet"), columns, metadata)
    return columns


def build_loader(merged_path, state_path, symbol, symbol_codes, block_rows):
    """A function without argument that loads one market."""
    def load():
        return load_market(merged_path, state_path, symbol, symbol_codes, block_rows)
    return load
