"""Tests of the phase 4 statistics on small cases computed by hand."""

import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.eda import histograms, return_stats
from src.eda.book_stats import BookStats
from src.eda.day_windows import OUTSIDE, DayWindow, build_day_windows, label_times
from src.eda.message_stats import MessageStats
from src.eda.move_stats import break_even_rate, build_starts, measure_moves
from src.eda.quotes import Quotes, load_quotes
from src.events.merged_schema import ACTION_CODES, LETTER_TYPE

SECOND = 1_000_000_000
LIMITS = ["18:00", "03:00", "08:30", "10:30", "16:00", "17:00"]


def make_quotes(rows):
    """rows: (second, bid, ask)."""
    seconds, bid, ask = np.array(rows).T
    return Quotes(seconds * SECOND, bid, ask, ask > bid)


def utc_ns(text):
    """Nanoseconds of an ISO time with its offset."""
    return int(datetime.datetime.fromisoformat(text).timestamp()) * SECOND


def test_windows_follow_new_york_time():
    windows = build_day_windows(datetime.date(2025, 2, 3), LIMITS)
    assert [window.name for window in windows][2] == "08:30-10:30"
    assert windows[0].start_ns == utc_ns("2025-02-02T18:00:00-05:00")
    assert windows[2].start_ns == utc_ns("2025-02-03T08:30:00-05:00")
    # In July, New York is at UTC-4.
    summer = build_day_windows(datetime.date(2025, 7, 8), LIMITS)
    assert summer[2].start_ns == utc_ns("2025-07-08T08:30:00-04:00")


def test_windows_must_cover_the_session():
    with pytest.raises(ValueError):
        build_day_windows(datetime.date(2025, 2, 3), ["18:00", "16:00"])


def test_labels_use_open_right_bounds():
    windows = [DayWindow("a", 10, 20), DayWindow("b", 20, 30)]
    labels = label_times(np.array([9, 10, 19, 20, 29, 30]), windows)
    assert labels.tolist() == [OUTSIDE, 0, 0, 1, 1, OUTSIDE]


def test_log_histogram_quantile_is_close_to_the_exact_one():
    durations = np.random.default_rng(1).lognormal(11, 3, 100_000).astype(np.int64)
    counts = np.bincount(histograms.to_log_bins(durations), minlength=histograms.log_bin_count())
    for level in [0.1, 0.5, 0.99]:
        found = histograms.histogram_quantile(counts, histograms.log_bin_centers(), level)
        assert found == pytest.approx(np.quantile(durations, level), rel=0.03)


def test_zero_durations_have_their_own_bin():
    assert histograms.to_log_bins(np.array([0, 1])).tolist() == [0, 1]


def test_sample_uses_the_last_known_quote_only():
    quotes = make_quotes([(1, 100, 102), (3, 104, 106), (5, 110, 108)])
    mids, spreads = quotes.sample(np.array([0, 1, 2, 3, 5]) * SECOND)
    # Before the first quote and with a crossed book: no price.
    np.testing.assert_array_equal(mids, [np.nan, 101, 101, 105, np.nan])
    np.testing.assert_array_equal(spreads, [np.nan, 2, 2, 2, np.nan])


def test_cost_uses_the_spread_at_both_ends():
    # The example of move_stats.py: 11 ticks, spread 2 then 3, commission 1.
    quotes = make_quotes([(0, 100, 102), (60, 110, 113)])
    window = DayWindow("a", 0, 60 * SECOND)
    moves, costs, missing = measure_moves(quotes, window, 60, 1.0)
    assert moves.tolist() == [10.5]
    assert costs.tolist() == [3.5]
    assert missing == 0


def test_windows_of_one_horizon_do_not_overlap_and_stay_inside():
    starts = build_starts(DayWindow("a", 0, 130 * SECOND), 60)
    assert starts.tolist() == [0, 60 * SECOND]


def test_break_even():
    # (2p - 1) x 10 = 2, so p = 60%.
    assert break_even_rate(np.array([5.0, 15.0]), np.array([2.0, 2.0])) == pytest.approx(0.6)


def test_kurtosis_and_autocorrelation():
    normal = np.random.default_rng(2).normal(size=200_000)
    assert return_stats.excess_kurtosis(normal) == pytest.approx(0, abs=0.06)
    assert return_stats.autocorrelation(np.array([1.0, -1.0] * 50)) == pytest.approx(-1)


def test_two_sessions_are_never_compared():
    joined = return_stats.join_sessions([np.array([1.0, 2.0]), np.array([3.0])])
    np.testing.assert_array_equal(joined, [1, 2, np.nan, 3, np.nan])


def test_minute_volatility():
    # Moves of about 3 and 4 basis points in the same minute: root of 9 + 16 = 5.
    quotes = make_quotes([(0, 9999, 10001), (30, 10002, 10004), (60, 10006, 10008)])
    volatility = return_stats.minute_volatility(quotes, 0, 60 * SECOND, 30)
    assert volatility == pytest.approx([5], rel=1e-3)


def write_states(path, rows):
    """rows: (second, bid, ask, bid size, ask size). One level on each side."""
    seconds, bid, ask, bid_size, ask_size = np.array(rows).T
    pq.write_table(pa.table({
        "ts_recv_ns": seconds * SECOND, "bid_price_0": bid, "ask_price_0": ask,
        "bid_size_0": bid_size, "ask_size_0": ask_size, "bid_count_0": bid_size, "ask_count_0": ask_size,
    }), path)


@pytest.mark.parametrize("block_rows", [1, 2, 100])
def test_spread_and_depth_are_weighted_by_time(tmp_path, block_rows):
    path = tmp_path / "states.parquet"
    # Window [10, 20): spread 1 during 8 s, crossed during 1 s, spread 3 during 1 s.
    write_states(path, [(5, 100, 101, 4, 4), (18, 102, 101, 9, 9), (19, 100, 103, 13, 13), (25, 100, 200, 1, 1)])
    stats = BookStats(1, 1, 1, 1)
    stats.add_session(0, 0, path, load_quotes(path), [DayWindow("a", 10 * SECOND, 20 * SECOND)], block_rows)
    times = stats.spread_time[0, 0, 0] / SECOND
    assert times[1] == 8 and times[3] == 1 and np.sum(times) == 9
    assert stats.invalid_time[0, 0, 0] == SECOND
    assert stats.level_means(0, [0])[1, 0] == pytest.approx((8 * 4 + 13) / 9)


def write_merged(path):
    """Two markets. NQ has events at 1 s, 2 s and 5 s. The event at 2 s has two messages."""
    rows = [(0, "ES", "A", 1, True), (1, "NQ", "A", 2, True), (2, "NQ", "T", 3, False), (2, "NQ", "C", 3, True),
            (3, "ES", "A", 1, True), (5, "NQ", "A", 1, True), (12, "NQ", "C", 1, True)]
    seconds, symbols, actions, sizes, is_last = zip(*rows)
    pq.write_table(pa.table({
        "ts_recv_ns": pa.array([second * SECOND for second in seconds]),
        "symbol": pa.array(symbols).cast(LETTER_TYPE), "action": pa.array(actions).cast(LETTER_TYPE),
        "size": pa.array(sizes, pa.uint32()), "is_last_in_event": pa.array(is_last),
    }), path)


@pytest.mark.parametrize("block_rows", [1, 3, 100])
def test_message_counts_do_not_depend_on_the_blocks(tmp_path, block_rows):
    path = tmp_path / "merged.parquet"
    write_merged(path)
    stats = MessageStats(["NQ", "ES"], 1, 1, 2)
    assert stats.add_session(0, path, [DayWindow("a", 0, 10 * SECOND)], block_rows) == 7
    assert stats.actions[0, 0, 0, ACTION_CODES["A"]] == 2
    assert stats.actions[0, 0, 1, ACTION_CODES["C"]] == 1       # after the close
    assert stats.sizes[0, 0, 0, 1, 3] == 1                      # one trade of 3 contracts
    assert stats.minute_volumes[0, 0, 0] == 3
    # NQ gaps: 1 s, then 3 s. The gap that ends after the close is not counted.
    bins = np.flatnonzero(stats.event_gaps[0, 0, 0])
    assert bins.tolist() == histograms.to_log_bins(np.array([1, 3]) * SECOND).tolist()
    # Messages 0, 2 and 4 are at 0, 2 and 3 s: two contexts of 2 messages.
    assert np.sum(stats.context_spans) == 2
