"""Tests of the NQ + ES merge on small files made by hand.

In `write_market`, a message is (ts, action, side, price, size, order_id, is_last, is_snapshot).
Its event_index is its place in the list.
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.events import stream_merge
from src.events.market_stream import MarketStream, find_real_rows
from src.events.merge_checks import MergeChecks
from src.events.merged_file import MergedFileWriter, verify_state_files
from src.normalization.mbo_schema import L3_SCHEMA

# NQ: A = [0], B = [1, 2]. ES: C = [0], D = [1]. ES C arrives in the middle of NQ B.
NQ_MESSAGES = [
    (100, "A", "B", 1000, 5, 1, True, False),
    (200, "A", "B", 1001, 5, 2, False, False),
    (300, "M", "B", 1003, 5, 1, True, False),
]
NQ_STATES = [(0, 100, 1000, 1010), (2, 300, 1003, 1010)]
NQ_PLACES = [(0, 0, 0, 0), (1, -1, 0, 0), (2, 0, 0, 0)]
ES_MESSAGES = [
    (250, "A", "A", 500, 1, 1, True, False),
    (400, "C", "A", 500, 1, 1, True, False),
]
ES_STATES = [(0, 250, 499, 500), (1, 400, 499, 501)]
ES_PLACES = [(0, 0, 0, 0), (1, 0, 0, 0)]


def write_market(folder, name, messages, states, places):
    """Writes the three input files of one market and opens them.

    states: (event_index, ts, best bid, best ask). places: (event_index, distance, orders, contracts).
    """
    rows = []
    for index, (ts, action, side, price, size, order_id, is_last, is_snapshot) in enumerate(messages):
        rows.append({
            "event_index": index, "ts_event_ns": ts - 10, "ts_recv_ns": ts, "sequence": index,
            "venue": "CME", "symbol": name.upper(), "instrument_id": 1, "action": action, "side": side,
            "price_ticks": price, "size": size, "order_id": order_id, "flags": 0,
            "is_last_in_event": is_last, "is_snapshot": is_snapshot,
        })
    state_rows = []
    for event_index, ts, bid, ask in states:
        state_rows.append({
            "event_index": event_index, "ts_recv_ns": ts, "bid_price_0": bid, "bid_size_0": 1,
            "ask_price_0": ask, "ask_size_0": 1,
        })
    place_rows = []
    for event_index, distance, orders, contracts in places:
        place_rows.append({
            "event_index": event_index, "distance_ticks": distance, "orders_ahead": orders,
            "contracts_ahead": contracts,
        })
    paths = [folder / (name + "_" + kind + ".parquet") for kind in ["mbo", "state", "queue"]]
    pq.write_table(pa.Table.from_pylist(rows, schema=L3_SCHEMA), paths[0])
    pq.write_table(pa.Table.from_pylist(state_rows), paths[1])
    pq.write_table(pa.Table.from_pylist(place_rows), paths[2])
    return MarketStream(name, name.upper(), paths[0], paths[1], paths[2], 2)


def merge_and_read(folder, streams, block_rows=100):
    """Runs the merge. Returns the columns of the file and its checks."""
    path = folder / "merged.parquet"
    writer = MergedFileWriter(path, streams, {"session_date": "2025-02-03"})
    for block in stream_merge.merge_blocks(streams, block_rows):
        writer.write(block)
    writer.finish()
    checks = MergeChecks(streams)
    checks.run(path, 2)
    return pq.read_table(path).to_pydict(), checks


def open_example(folder):
    """The NQ and ES messages at the top of this file."""
    nq = write_market(folder, "nq", NQ_MESSAGES, NQ_STATES, NQ_PLACES)
    es = write_market(folder, "es", ES_MESSAGES, ES_STATES, ES_PLACES)
    return [nq, es]


def test_es_arrives_in_the_middle_of_a_nq_event(tmp_path):
    """At 250, the NQ event B has started but is not finished: ES must see the book after A."""
    columns, checks = merge_and_read(tmp_path, open_example(tmp_path))
    assert columns["ts_recv_ns"] == [100, 200, 250, 300, 400]
    assert columns["symbol"] == ["NQ", "NQ", "ES", "NQ", "ES"]
    assert columns["event_index"] == [0, 1, 0, 2, 1]
    assert columns["nq_state_row"] == [-1, 0, 0, 0, 1]
    assert columns["es_state_row"] == [-1, -1, -1, 0, 0]
    assert checks.switches_inside_event == 1
    assert checks.problem_count() == 0


def test_new_distance_is_only_for_modified_orders(tmp_path):
    """Order 1 goes from 1000 (the best bid before the event) to 1003: old place 0, new place -3."""
    columns, _ = merge_and_read(tmp_path, open_example(tmp_path))
    assert columns["distance_ticks"] == [0, -1, 0, 0, 0]
    assert columns["new_distance_ticks"] == [None, None, None, -3, None]


def test_distance_of_an_ask_has_the_other_sign():
    """An ask is behind the best price when it is higher."""

    class States:
        """Best bid 100, best ask 103."""

        best_bid = np.array([100], dtype=np.int32)
        best_ask = np.array([103], dtype=np.int32)

    rows = np.array([0, 0, -1])
    sides = np.array([0, 1, 0])            # A, B, A
    distance = stream_merge.distance_to_best(States, rows, sides, np.array([105, 98, 105]))
    assert distance.tolist() == [2, 2, stream_merge.NO_VALUE]


def test_blocks_give_the_same_file(tmp_path):
    """The size of the blocks must not change the result."""
    whole, _ = merge_and_read(tmp_path, open_example(tmp_path))
    in_blocks, checks = merge_and_read(tmp_path, open_example(tmp_path), block_rows=1)
    assert in_blocks == whole
    assert checks.problem_count() == 0


def test_equal_times_give_no_information(tmp_path):
    """Same ts_recv: NQ is first, but ES does not see the new NQ book, and NQ does not see ES."""
    nq = write_market(tmp_path, "nq", [(100, "A", "B", 1000, 5, 1, True, False)], [(0, 100, 1000, 1010)], [(0, 0, 0, 0)])
    es = write_market(tmp_path, "es", [(100, "A", "B", 500, 5, 1, True, False)], [(0, 100, 500, 510)], [(0, 0, 0, 0)])
    columns, checks = merge_and_read(tmp_path, [nq, es])
    assert columns["symbol"] == ["NQ", "ES"]
    assert columns["nq_state_row"] == [-1, -1]
    assert columns["es_state_row"] == [-1, -1]
    assert checks.shared_instants == 1
    assert checks.problem_count() == 0


def test_same_market_same_time_keeps_the_event_order(tmp_path):
    """Two NQ events in one packet: the second one sees the book after the first one."""
    messages = [(100, "A", "B", 1000, 5, 1, True, False), (100, "A", "B", 1000, 5, 2, True, False)]
    nq = write_market(tmp_path, "nq", messages, [(0, 100, 1000, 1010), (1, 100, 1000, 1010)], [(0, 0, 0, 0), (1, 0, 1, 5)])
    es = write_market(tmp_path, "es", ES_MESSAGES, ES_STATES, ES_PLACES)
    columns, checks = merge_and_read(tmp_path, [nq, es])
    assert columns["nq_state_row"][:2] == [-1, 0]
    assert checks.problem_count() == 0


def test_sunday_snapshot_is_removed_with_its_first_message(tmp_path):
    """The R of the Sunday snapshot has no snapshot flag, but it must leave with the others."""
    snapshot = [
        (10, "R", "N", None, 0, 0, False, False),
        (10, "A", "B", 999, 5, 8, False, True),
        (10, "A", "A", 1010, 5, 9, True, True),
    ]
    states = [(3, 100, 1000, 1010), (5, 300, 1003, 1010)]
    places = [(3, 0, 0, 0), (4, -1, 0, 0), (5, 0, 0, 0)]
    nq = write_market(tmp_path, "nq", snapshot + NQ_MESSAGES, states, places)
    es = write_market(tmp_path, "es", ES_MESSAGES, ES_STATES, ES_PLACES)
    columns, checks = merge_and_read(tmp_path, [nq, es])
    assert nq.snapshot_row_count == 3
    assert "R" not in columns["action"]
    assert columns["event_index"] == [3, 4, 0, 5, 1]
    assert columns["nq_state_row"] == [-1, 0, 0, 0, 1]
    assert checks.problem_count() == 0


def test_a_real_clear_is_kept():
    """An R outside a snapshot is a real event."""
    is_real = find_real_rows(np.array([True, False, True]), np.array([False, False, True]))
    assert is_real.tolist() == [True, False, False]


def test_a_cut_event_is_an_error():
    """A file that stops before F_LAST is not complete."""
    with pytest.raises(ValueError):
        find_real_rows(np.array([True, False]), np.array([False, False]))


def test_the_checks_see_a_pointer_to_the_future(tmp_path, monkeypatch):
    """A merge with the classic mistake (state known at the same time or later) must be refused."""

    def find_state_with_lookahead(state_keys, keys):
        return np.searchsorted(state_keys, keys, side="right").astype(np.int32)

    monkeypatch.setattr(stream_merge, "find_other_state", find_state_with_lookahead)
    streams = open_example(tmp_path)
    streams[0].states.event_index = np.array([0, 2, 9])
    streams[0].states.ts_recv_ns = np.array([100, 300, 900])
    streams[0].states.best_bid = np.array([1000, 1003, 1003])
    streams[0].states.best_ask = np.array([1010, 1010, 1010])
    streams[1].states.event_index = np.array([0, 1, 9])
    streams[1].states.ts_recv_ns = np.array([250, 400, 900])
    _, checks = merge_and_read(tmp_path, streams)
    assert checks.problems["future_pointers"] > 0


def test_changed_book_states_are_refused(tmp_path):
    """The pointers are only right for the exact files of the merge."""
    streams = open_example(tmp_path)
    merge_and_read(tmp_path, streams)
    paths = {"nq": streams[0].state_path, "es": streams[1].state_path}
    verify_state_files(tmp_path / "merged.parquet", paths)
    table = pq.read_table(paths["nq"])
    pq.write_table(table.slice(1), paths["nq"])
    with pytest.raises(ValueError):
        verify_state_files(tmp_path / "merged.parquet", paths)
