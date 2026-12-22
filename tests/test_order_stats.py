"""Tests of the lives, the stays and the sweeps on small cases computed by hand."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.eda.day_windows import DayWindow
from src.eda.histograms import to_log_bins
from src.eda.order_life import ALIVE, CANCELLED, EXPIRED, FILLED, MOVED, PARTIAL, measure_orders
from src.eda.order_rows import group_by_order, read_order_rows
from src.eda.order_stats import OrderStats, group_names
from src.eda.sweep_stats import SweepStats, group_trades, read_trades
from src.events.merged_schema import LETTER_TYPE

MS = 1_000_000
CODES = {"NQ": 0, "ES": 1}
WINDOWS = [DayWindow("a", 0, 1000 * MS)]
LIMITS = [0, 1, 2, 6, 11, 51]


def write_merged(path, rows):
    """rows: (ms, symbol, action, side, price, size, order, is_last, distance, new distance)."""
    ms, symbol, action, side, price, size, order_id, is_last, distance, new_distance = zip(*rows)
    times = pa.array([int(value * MS) for value in ms])
    pq.write_table(pa.table({
        "ts_recv_ns": times, "ts_event_ns": times,
        "symbol": pa.array(symbol).cast(LETTER_TYPE), "action": pa.array(action).cast(LETTER_TYPE),
        "side": pa.array(side).cast(LETTER_TYPE), "price_ticks": pa.array(price, pa.int32()),
        "size": pa.array(size, pa.uint32()), "order_id": pa.array(order_id, pa.uint64()),
        "is_last_in_event": pa.array(is_last), "distance_ticks": pa.array(distance, pa.int32()),
        "new_distance_ticks": pa.array(new_distance, pa.int32()),
    }), path)


def order_message(ms, action, order_id, size=1, is_last=True, distance=0, new_distance=None, symbol="NQ"):
    """One message A, C, M or F."""
    return (ms, symbol, action, "B", 100, size, order_id, is_last, distance, new_distance)


def measure(path, rows, block_rows=100):
    """Writes the rows, then measures the orders of NQ."""
    write_merged(path, rows)
    grouped = group_by_order(read_order_rows(path, "NQ", CODES, WINDOWS, block_rows))
    return measure_orders(grouped, WINDOWS[-1].end_ns)


@pytest.mark.parametrize("block_rows", [1, 2, 100])
def test_one_life_and_two_stays(tmp_path, block_rows):
    # The example of order_life.py, with an ES order that has the same number in between.
    rows = [order_message(0, "A", 7, distance=1), order_message(10, "C", 7, symbol="ES"),
            order_message(40, "M", 7, distance=1, new_distance=0), order_message(50, "C", 7)]
    lives, stays, modifications = measure(tmp_path / "m.parquet", rows, block_rows)
    assert lives.duration_ns.tolist() == [50 * MS]
    assert lives.ending.tolist() == [CANCELLED]
    assert lives.distance.tolist() == [1]
    assert stays.duration_ns.tolist() == [40 * MS, 10 * MS]
    assert stays.ending.tolist() == [MOVED, CANCELLED]
    assert stays.distance.tolist() == [1, 0]
    assert modifications.tolist() == [1]


def test_a_change_of_size_does_not_end_a_stay(tmp_path):
    rows = [order_message(0, "A", 7, 3), order_message(40, "M", 7, 2, new_distance=0), order_message(50, "C", 7, 2)]
    _, stays, _ = measure(tmp_path / "m.parquet", rows)
    assert stays.duration_ns.tolist() == [50 * MS]


def test_endings(tmp_path):
    rows = [
        order_message(1, "A", 1, 2), order_message(2, "A", 2, 5), order_message(3, "A", 3), order_message(4, "A", 4),
        order_message(5, "A", 5, 5),
        # Order 1: two fills in the same event cover its size. Order 2: one fill, then a cancel later.
        order_message(6, "F", 1, 1, False), order_message(6, "F", 1, 1, False), order_message(6, "F", 2, 1, False),
        order_message(6, "C", 1, 2, False), order_message(6, "M", 2, 4, new_distance=0),
        order_message(7, "C", 2, 4),
        # Order 5: a fill of 1, and the rest is cancelled in the same event.
        order_message(8, "F", 5, 1, False), order_message(8, "C", 5, 5),
        # Order 3 is cancelled after the close. Order 4 is never removed.
        order_message(1001, "C", 3),
    ]
    lives, _, _ = measure(tmp_path / "m.parquet", rows)
    assert lives.ending.tolist() == [FILLED, PARTIAL, EXPIRED, ALIVE, PARTIAL]


def test_an_order_from_before_the_session_has_no_life_but_can_have_a_stay(tmp_path):
    rows = [order_message(10, "M", 7, distance=5, new_distance=2), order_message(30, "C", 7), order_message(40, "C", 8)]
    lives, stays, _ = measure(tmp_path / "m.parquet", rows)
    assert lives.has_start.tolist() == [False, False]
    assert stays.has_start.tolist() == [True, False]
    assert stays.duration_ns[0] == 20 * MS


def test_an_order_id_used_twice_gives_two_lives(tmp_path):
    rows = [order_message(0, "A", 7), order_message(1, "C", 7), order_message(5, "A", 7), order_message(8, "C", 7)]
    lives, _, _ = measure(tmp_path / "m.parquet", rows)
    assert lives.duration_ns.tolist() == [1 * MS, 3 * MS]


def test_histogram_places(tmp_path):
    path = tmp_path / "m.parquet"
    rows = [order_message(0, "A", 1, distance=-3), order_message(5, "C", 1), order_message(6, "A", 2, distance=5),
            order_message(7, "A", 3, distance=60), order_message(8, "C", 2), order_message(9, "C", 9)]
    write_merged(path, rows)
    stats = OrderStats(1, 1, 1, LIMITS)
    stats.add_session(0, 0, path, "NQ", CODES, WINDOWS, 100)
    counts = stats.lives.durations[0, 0, 0]
    assert counts[0, CANCELLED, to_log_bins(np.array([5 * MS]))[0]] == 1
    assert counts[3, CANCELLED, to_log_bins(np.array([2 * MS]))[0]] == 1
    assert np.sum(counts[6, ALIVE]) == 1
    assert np.sum(counts) == 3
    assert stats.lives.without_start[0, 0] == 1
    assert stats.distance_names[3] == "2 to 5" and len(stats.distance_names) == counts.shape[0]


def test_group_names():
    assert group_names([0, 1, 2, 6]) == ["0", "1", "2 to 5", "more than 5"]


def trade(ms, price, size, order_id, is_last=False, side="B"):
    """One T message."""
    return (ms, "NQ", "T", side, price, size, order_id, is_last, None, None)


@pytest.mark.parametrize("block_rows", [1, 2, 100])
def test_sweeps(tmp_path, block_rows):
    path = tmp_path / "m.parquet"
    # The example of sweep_stats.py. The order 7 comes first in the file, but 3 is a smaller number.
    rows = [trade(1, 100, 1, 7), trade(1, 101, 6, 7), trade(1, 101, 1, 3), order_message(1, "C", 50),
            trade(2, 101, 4, 9, True), trade(3, 100, 20, 0, True, "N")]
    write_merged(path, rows)
    stats = SweepStats(1, 1, 1)
    stats.add_session(0, 0, path, "NQ", CODES, WINDOWS, block_rows)
    assert stats.sizes[0, 0, 0, 1, 7] == 1              # one sweep of 7 contracts on 2 prices
    assert stats.sizes[0, 0, 0, 0, 4] == 1              # one simple order of 4 contracts
    assert np.sum(stats.sizes) == 2
    assert stats.contracts[0, 0, 0, :2].tolist() == [4, 7]
    assert stats.span_ticks[0, 0, 0, 1] == 1
    assert stats.followers[0, 0] == 1 and stats.follower_contracts[0, 0] == 1
    assert stats.older_followers[0, 0] == 1
    assert stats.auction_contracts[0, 0] == 20


def test_two_fills_at_the_same_price_are_one_level(tmp_path):
    path = tmp_path / "m.parquet"
    write_merged(path, [trade(1, 100, 1, 7), trade(1, 100, 2, 7), trade(1, 103, 1, 7, True)])
    orders = group_trades(read_trades(path, "NQ", CODES, WINDOWS, 100))
    assert orders.levels.tolist() == [2]
    assert orders.span_ticks.tolist() == [3]
    assert orders.contracts.tolist() == [4]
