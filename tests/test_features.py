"""Tests of the classic features: small cases computed by hand, and no look at the future."""

import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.calendars.cme_sessions import CmeSession
from src.calendars.macro_calendar import load_major_times, minutes_since_release, minutes_to_release
from src.eda.quotes import Quotes
from src.events.merged_schema import LETTER_TYPE
from src.features.feature_run import compute_session
from src.features.feature_sets import (
    add_barrier_features, build_matrix, is_signed, knows_direction, list_features, mirror_matrix,
)
from src.features.market_data import MarketData, TradeTable, read_messages
from src.features.window_features import (
    book_features, fast_features, find_fast_starts, flow_contracts, move_in_basis_points, ofi_share, sum_between,
)
from src.labels.price_path import FirstReach

SECOND = 1_000_000_000
SESSION_SECONDS = 2400
LEVELS = 10


class FakeStates:
    """The columns of a `book_state` file, in memory."""

    def __init__(self, columns):
        self.columns = columns

    def read(self, name):
        return self.columns[name]


def build_market(message_ts, trades, columns):
    """trades: (times, is_buy, contracts, levels). columns: the `book_state` columns."""
    has_both_sides = (columns["bid_size_0"] > 0) & (columns["ask_size_0"] > 0)
    bid = columns["bid_price_0"]
    ask = columns["ask_price_0"]
    quotes = Quotes(columns["ts_recv_ns"], bid, ask, has_both_sides & (ask > bid))
    return MarketData(message_ts, TradeTable(*trades), quotes, FakeStates(columns))


def random_columns(seed, count=6000):
    """A random `book_state` file."""
    generator = np.random.default_rng(seed)
    times = np.sort(generator.integers(0, SESSION_SECONDS * SECOND, count))
    times[0] = 0
    bid = 86_000 + np.cumsum(generator.integers(-1, 2, count))
    ask = bid + generator.integers(1, 4, count)
    columns = {"ts_recv_ns": times, "ofi": generator.integers(-5, 6, count)}
    for side, best, step in [("bid", bid, -1), ("ask", ask, 1)]:
        for name in ["added", "cancelled", "executed"]:
            columns[side + "_" + name] = generator.integers(0, 5, count)
        price = best
        for level in range(LEVELS):
            columns[side + "_price_" + str(level)] = price
            columns[side + "_size_" + str(level)] = generator.integers(1, 9, count)
            columns[side + "_count_" + str(level)] = generator.integers(1, 5, count)
            price = price + step * generator.integers(1, 3, count)
    return columns


def random_parts(seed):
    """Times of the messages, trades and book states of a random market."""
    generator = np.random.default_rng(seed + 100)
    message_ts = np.sort(generator.integers(0, SESSION_SECONDS * SECOND, 12_000))
    trade_ts = np.sort(generator.integers(0, SESSION_SECONDS * SECOND, 800))
    trades = (trade_ts, generator.random(800) < 0.5, generator.integers(1, 9, 800), generator.integers(1, 4, 800))
    return message_ts, trades, random_columns(seed)


def compute(target_parts, other_parts, message_count=300):
    """Features of a fake session that opens at 0."""
    end = SESSION_SECONDS * SECOND
    session = CmeSession(datetime.date(2025, 2, 3), 0, 0, end, end)
    return compute_session(
        lambda: build_market(*target_parts), lambda: build_market(*other_parts), session,
        np.array([1200 * SECOND]), message_count, 1,
    )


def cut_parts(parts, cut_ns):
    """The same market, without anything after the cut."""
    message_ts, trades, columns = parts
    is_trade_kept = trades[0] <= cut_ns
    is_state_kept = columns["ts_recv_ns"] <= cut_ns
    return (
        message_ts[message_ts <= cut_ns],
        tuple(values[is_trade_kept] for values in trades),
        {name: values[is_state_kept] for name, values in columns.items()},
    )


def flip_parts(parts):
    """The same market with up and down exchanged. Prices turn around 172,000 / 2."""
    message_ts, trades, columns = parts
    flipped = {"ts_recv_ns": columns["ts_recv_ns"], "ofi": -columns["ofi"]}
    for name, values in columns.items():
        if name.startswith("bid_"):
            new_name = "ask_" + name[4:]
        elif name.startswith("ask_"):
            new_name = "bid_" + name[4:]
        else:
            continue
        if "_price_" in name:
            flipped[new_name] = 172_000 - values
        else:
            flipped[new_name] = values
    return message_ts, (trades[0], ~trades[1], trades[2], trades[3]), flipped


def test_flow_of_the_example():
    # Decision at 100 s, window of 60 s. The trade at exactly 40 s is too old, the one at 100 s counts.
    times = np.array([40, 41, 100, 101]) * SECOND
    trades = TradeTable(times, np.array([True, True, False, False]), np.array([99, 60, 40, 99]), np.ones(4))
    decisions = np.array([100 * SECOND])
    share, contracts = flow_contracts(trades, decisions - 60 * SECOND + 1, decisions)
    assert contracts[0] == 100
    assert share[0] == pytest.approx(0.20)


def test_nothing_happened_gives_zero():
    trades = TradeTable(np.array([1]), np.array([True]), np.array([5]), np.ones(1))
    share, contracts = flow_contracts(trades, np.array([10]), np.array([20]))
    assert share[0] == 0
    assert contracts[0] == 0


def test_last_messages():
    message_ts = np.array([1, 2, 3, 3, 9])
    starts, is_known = find_fast_starts(message_ts, np.array([2, 3, 8]), 3)
    assert is_known.tolist() == [False, True, True]
    assert starts[1:].tolist() == [2, 2]


def test_maximum_between_equals_a_simple_search():
    generator = np.random.default_rng(5)
    values = generator.integers(0, 1000, 137)
    first = generator.integers(0, 137, 2000)
    last = np.minimum(first + generator.integers(0, 137, 2000), 136)
    found = FirstReach(values).maximum_between(first, last)
    for first_row, last_row, result in zip(first, last, found):
        assert result == np.max(values[first_row:last_row + 1])


def test_book_features_by_hand():
    columns = random_columns(1, count=1)
    for level in range(LEVELS):
        for side in ["bid", "ask"]:
            columns[side + "_size_" + str(level)] = np.array([1])
            columns[side + "_count_" + str(level)] = np.array([1])
        columns["bid_price_" + str(level)] = np.array([100 - level])
        columns["ask_price_" + str(level)] = np.array([102 + 2 * level])
    columns["bid_size_0"] = np.array([3])
    market = build_market(np.array([0]), ([0], np.array([True]), np.array([1]), np.array([1])), columns)
    features = book_features(market, np.array([5]))
    assert features["size_imbalance_1"][0] == pytest.approx((3 - 1) / 4)
    assert features["size_imbalance_5"][0] == pytest.approx((7 - 5) / 12)
    assert features["order_imbalance_5"][0] == 0
    # The asks have holes: 8 ticks for 5 levels, against 4 for the bids.
    assert features["gap_imbalance"][0] == pytest.approx((8 - 4) / 12)
    assert features["depth_orders"][0] == pytest.approx(np.log(11))


def test_move_starts_from_the_price_before_the_window():
    columns = random_columns(2, count=3)
    columns["ts_recv_ns"] = np.array([0, 50, 80])
    columns["bid_price_0"] = np.array([9_999, 10_009, 10_019])
    columns["ask_price_0"] = np.array([10_001, 10_011, 10_021])
    market = build_market(np.array([0]), ([0], np.array([True]), np.array([1]), np.array([1])), columns)
    # The change at 50 is the first thing in the window: the move contains it.
    move = move_in_basis_points(market.path, np.array([50]), np.array([79]))
    assert move[0] == pytest.approx(10.0)


def test_fast_features_equal_a_simple_loop():
    message_ts, trades, columns = random_parts(3)
    market = build_market(message_ts, trades, columns)
    times = np.arange(200, SESSION_SECONDS, 37) * SECOND
    starts, is_known = find_fast_starts(message_ts, times, 300)
    features = fast_features(market, starts, is_known, times)
    for number, (start, end) in enumerate(zip(starts, times)):
        in_trades = (trades[0] >= start) & (trades[0] <= end)
        in_states = (columns["ts_recv_ns"] >= start) & (columns["ts_recv_ns"] <= end)
        signs = np.where(trades[1], 1, -1)[in_trades]
        sizes = trades[2][in_trades]
        sweeps = trades[3][in_trades] >= 2
        ofi = columns["ofi"][in_states]
        assert features["fast_flow_orders"][number] == pytest.approx(np.mean(signs))
        assert features["fast_flow_sweeps"][number] == pytest.approx(np.sum((signs * sizes)[sweeps]) / np.sum(sizes))
        assert features["fast_ofi"][number] == pytest.approx(np.sum(ofi) / np.sum(np.abs(ofi)))
        first_state = np.flatnonzero(in_states)[0] - 1
        mids = ((columns["bid_price_0"] + columns["ask_price_0"]) / 2)[first_state:np.flatnonzero(in_states)[-1] + 1]
        expected_range = (np.max(mids) - np.min(mids)) / np.min(mids) * 10_000
        assert features["fast_range_bp"][number] == pytest.approx(expected_range)


def test_the_future_never_changes_a_feature():
    """Everything after the cut is removed: the features before the cut must be exactly the same."""
    target = random_parts(10)
    other = random_parts(20)
    complete = compute(target, other)
    for cut_ns in [1900 * SECOND, 2000 * SECOND + 123]:
        shortened = compute(cut_parts(target, cut_ns), cut_parts(other, cut_ns))
        is_before = complete["decision_ts_ns"] <= cut_ns
        for name in complete:
            np.testing.assert_array_equal(complete[name][is_before], shortened[name][is_before], err_msg=name)
        # The test is able to see a difference: later features do change.
        assert np.any(complete["own_ofi_60"][~is_before] != shortened["own_ofi_60"][~is_before])


def test_an_event_without_an_end_is_not_known(tmp_path):
    """The aggressor of event 2 is still trading: its order is not counted yet."""
    rows = [(1, "T", "B", 100, 2, 7, True), (2, "T", "A", 99, 3, 8, False), (3, "T", "A", 98, 1, 8, True)]
    results = []
    for row_count in [2, 3]:
        ts, action, side, price, size, order_id, is_last = zip(*rows[:row_count])
        path = tmp_path / (str(row_count) + ".parquet")
        pq.write_table(pa.table({
            "ts_recv_ns": pa.array(ts, pa.int64()), "symbol": pa.array(["NQ"] * row_count).cast(LETTER_TYPE),
            "action": pa.array(action).cast(LETTER_TYPE), "side": pa.array(side).cast(LETTER_TYPE),
            "price_ticks": pa.array(price, pa.int32()), "size": pa.array(size, pa.uint32()),
            "order_id": pa.array(order_id, pa.uint64()), "is_last_in_event": pa.array(is_last),
        }), path)
        results.append(read_messages(path, "NQ", {"NQ": 0}, 100)[1])
    assert results[0].ts_ns.tolist() == [1]
    assert results[1].ts_ns.tolist() == [1, 3]
    assert results[1].direction.tolist() == [1, -1]
    assert results[1].contracts.tolist() == [2, 4]
    assert results[1].is_sweep.tolist() == [False, True]


def test_version_sizes():
    assert [len(list_features(version)) for version in range(5)] == [5, 19, 43, 35, 85]
    for version in range(5):
        names = list_features(version)
        assert len(set(names)) == len(names)
        assert "mid_ticks" not in names
        assert "decision_ts_ns" not in names
        assert knows_direction(version) == (version > 0)


def test_mirror_equals_the_features_of_the_flipped_market():
    """The rule "change the sign" gives the features of a market where up and down are exchanged."""
    target = random_parts(30)
    other = random_parts(40)
    barrier = np.full(SESSION_SECONDS, 20.0)
    normal = compute(target, other)
    flipped = compute(flip_parts(target), flip_parts(other))
    names, matrix = build_matrix(add_barrier_features(normal, barrier), 4)
    flipped_matrix = build_matrix(add_barrier_features(flipped, barrier), 4)[1]
    # The flipped prices are not exactly the same level, so the basis points differ very little.
    np.testing.assert_allclose(mirror_matrix(names, matrix), flipped_matrix, rtol=0.02, atol=0.02)
    assert is_signed("own_ofi_60") and is_signed("gap_fast") and is_signed("other_place_in_range")
    assert not is_signed("own_volatility_ratio_60") and not is_signed("other_spread_ticks")


def test_move_in_barriers():
    # 10 ticks at 100,000 = 1 bp. A barrier of 40 ticks = 4 bp. So +0.25 barrier.
    columns = compute(random_parts(50), random_parts(60))
    columns = {name: values[-1:] for name, values in columns.items()}
    columns["mid_ticks"] = np.array([100_000.0])
    columns["own_move_bp_60"] = np.array([1.0])
    columns["other_move_bp_60"] = np.array([2.0])
    result = add_barrier_features(columns, np.array([40.0]))
    assert result["own_move_60"][0] == pytest.approx(0.25)
    assert result["gap_60"][0] == pytest.approx(-0.25)


def test_calendar(tmp_path):
    path = tmp_path / "macro.yaml"
    path.write_text(
        'major_types: ["NFP"]\n'
        'releases:\n'
        '  - {date: "2025-02-04", time: "10:00", type: "JOLTS"}\n'
        '  - {date: "2025-02-07", time: "08:30", type: "NFP"}\n', encoding="utf-8")
    releases = load_major_times(path)
    expected = datetime.datetime(2025, 2, 7, 13, 30, tzinfo=datetime.timezone.utc)
    assert releases.tolist() == [int(expected.timestamp()) * SECOND]
    times = releases[0] + np.array([-120, -20, 0, 15]) * 60 * SECOND
    assert minutes_to_release(times, releases).tolist() == [60, 20, 60, 60]
    assert minutes_since_release(times, releases).tolist() == [60, 60, 0, 15]


def test_sum_between_and_ofi_use_both_ends():
    ts_ns = np.array([10, 20, 30])
    assert sum_between(ts_ns, np.array([1, 2, 4]), np.array([20]), np.array([30])).tolist() == [6]
    columns = random_columns(4, count=3)
    columns["ts_recv_ns"] = ts_ns
    columns["ofi"] = np.array([5, -3, 1])
    market = build_market(np.array([0]), ([0], np.array([True]), np.array([1]), np.array([1])), columns)
    assert ofi_share(market, [np.array([20])], np.array([30]))[0][0] == pytest.approx(-0.5)


def drop_start(parts, start_ns):
    """The same market without what happened before a time, as after a broken Sunday."""
    message_ts, trades, columns = parts
    is_kept = columns["ts_recv_ns"] >= start_ns
    return (message_ts[message_ts >= start_ns], tuple(values[trades[0] >= start_ns] for values in trades),
            {name: values[is_kept] for name, values in columns.items()})


def test_missing_first_hours_never_give_a_short_window():
    """Without the first 200 s, a window is empty or exactly the same. Never computed on a part of its past."""
    start_ns = 200 * SECOND
    complete = compute(random_parts(1), random_parts(2))
    cut = compute(drop_start(random_parts(1), start_ns), drop_start(random_parts(2), start_ns))
    ages = (complete["decision_ts_ns"] - start_ns) / SECOND
    for role in ["own_", "other_"]:
        for seconds in [10, 30, 60, 300, 900, 1800]:
            for name in ["move_bp_", "ofi_", "flow_contracts_"]:
                column = role + name + str(seconds)
                is_known = np.isfinite(cut[column])
                assert not is_known[ages < seconds].any()
                assert is_known[ages > seconds + 5].all()
                assert np.array_equal(cut[column][is_known], complete[column][is_known])
