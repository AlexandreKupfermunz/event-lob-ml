"""Features of one market at each decision, from the book of now and from windows of the past.

A window is [start, end]. Its end is always the decision, so nothing comes after it.
Example: decision at 9:45:00, slow window of 60 s. We add what arrived after 9:44:00 and until
9:45:00 included. Buyers took 60 contracts and sellers 40: flow = (60 - 40) / 100 = +0.20.

The moves are in basis points here. They are divided by the barrier later (feature_sets.py),
because the barrier depends on the horizon and on the training days of the round.
"""

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND
from src.eda.quotes import BASIS_POINTS

NEAR_LEVELS = 5
SLOW_SECONDS = [10, 30, 60, 300, 900, 1800]
VOLATILITY_SECONDS = [60, 300, 900]
ACTIVITY_SECONDS = [60, 300]
REFERENCE_SECONDS = 1800


def signed_share(signed_sum, total):
    """signed_sum / total, between -1 and 1. 0 when nothing happened: no pressure on any side."""
    return np.divide(signed_sum, total, out=np.zeros(len(total)), where=np.asarray(total) > 0)


def sum_between(ts_ns, values, start_ns, end_ns):
    """Sum of the values known in [start, end], for each decision."""
    first_rows = np.searchsorted(ts_ns, start_ns, side="left")
    end_rows = np.searchsorted(ts_ns, end_ns, side="right")
    totals = np.concatenate([[0], np.cumsum(values, dtype=np.int64)])
    return totals[end_rows] - totals[first_rows]


def find_fast_starts(message_ts_ns, times_ns, message_count):
    """Time of the oldest of the last `message_count` messages. Returns (starts, is_known)."""
    end_rows = np.searchsorted(message_ts_ns, times_ns, side="right")
    first_rows = end_rows - message_count
    is_known = first_rows >= 0
    starts = message_ts_ns[np.maximum(first_rows, 0)]
    return np.where(is_known, starts, times_ns), is_known


def move_in_basis_points(path, start_ns, end_ns):
    """Move of the mid price during the window, from the price just before it."""
    before = path.mid_at(start_ns - 1)
    return (path.mid_at(end_ns) - before) / before * BASIS_POINTS


def hide_unknown(features, is_known):
    """Puts NaN where the past is too short."""
    for name in features:
        features[name] = np.where(is_known, features[name], np.nan)
    return features


def book_features(market, times_ns):
    """The last complete book: who waits, and where are the holes?"""
    rows = market.quotes.rows_at(times_ns)
    is_known = rows >= 0
    rows = np.maximum(rows, 0)
    sizes = {}
    counts = {}
    spans = {}
    for side in ["bid", "ask"]:
        size_levels = []
        count_levels = []
        for level in range(NEAR_LEVELS):
            size_levels.append(market.states.read(side + "_size_" + str(level))[rows].astype(np.int64))
            count_levels.append(market.states.read(side + "_count_" + str(level))[rows].astype(np.int64))
        sizes[side] = np.array(size_levels)
        counts[side] = np.sum(count_levels, axis=0)
        last_level = str(NEAR_LEVELS - 1)
        best_prices = market.states.read(side + "_price_0")[rows].astype(np.float64)
        last_prices = market.states.read(side + "_price_" + last_level)[rows].astype(np.float64)
        has_all_levels = size_levels[-1] > 0
        spans[side] = np.where(has_all_levels, np.abs(last_prices - best_prices), np.nan)
    bid_total = np.sum(sizes["bid"], axis=0)
    ask_total = np.sum(sizes["ask"], axis=0)
    features = {
        "size_imbalance_1": signed_share(sizes["bid"][0] - sizes["ask"][0], sizes["bid"][0] + sizes["ask"][0]),
        "size_imbalance_5": signed_share(bid_total - ask_total, bid_total + ask_total),
        "order_imbalance_5": signed_share(counts["bid"] - counts["ask"], counts["bid"] + counts["ask"]),
        "gap_imbalance": (spans["ask"] - spans["bid"]) / (spans["ask"] + spans["bid"]),
        "depth_orders": np.log1p(counts["bid"] + counts["ask"]),
    }
    return hide_unknown(features, is_known)


def ofi_share(market, starts_by_window, times_ns):
    """Sum of the OFI / sum of its absolute values, for each window."""
    ofi = market.states.read("ofi")
    results = []
    for starts in starts_by_window:
        signed = sum_between(market.quotes.ts_ns, ofi, starts, times_ns)
        total = sum_between(market.quotes.ts_ns, np.abs(ofi), starts, times_ns)
        results.append(signed_share(signed, total))
    return results


def net_added_share(market, starts, times_ns):
    """(contracts added - cancelled) of the bids, minus the same for the asks."""
    sums = {}
    for name in ["bid_added", "bid_cancelled", "ask_added", "ask_cancelled"]:
        sums[name] = sum_between(market.quotes.ts_ns, market.states.read(name), starts, times_ns)
    signed = (sums["bid_added"] - sums["bid_cancelled"]) - (sums["ask_added"] - sums["ask_cancelled"])
    return signed_share(signed, sum(sums.values()))


def flow_contracts(trades, starts, times_ns):
    """Contracts of the buyers - contracts of the sellers. Returns (share, all the contracts)."""
    signed = sum_between(trades.ts_ns, trades.direction * trades.contracts, starts, times_ns)
    total = sum_between(trades.ts_ns, trades.contracts, starts, times_ns)
    return signed_share(signed, total), total


def fast_features(market, starts, is_known, times_ns):
    """What happened during the last messages of the target market."""
    trades = market.trades
    flow, contracts = flow_contracts(trades, starts, times_ns)
    order_count = sum_between(trades.ts_ns, np.ones(len(trades.ts_ns)), starts, times_ns)
    order_flow = sum_between(trades.ts_ns, trades.direction, starts, times_ns)
    sweep_flow = sum_between(trades.ts_ns, trades.direction * trades.contracts * trades.is_sweep, starts, times_ns)
    highs, lows = market.path.high_low_between(starts - 1, times_ns)
    message_count = sum_between(market.message_ts_ns, np.ones(len(market.message_ts_ns)), starts, times_ns)
    features = {
        "fast_ofi": ofi_share(market, [starts], times_ns)[0],
        "fast_flow_contracts": flow,
        "fast_flow_orders": signed_share(order_flow, order_count),
        "fast_flow_sweeps": signed_share(sweep_flow, contracts),
        "fast_net_added": net_added_share(market, starts, times_ns),
        "fast_volume": np.log1p(contracts),
        "fast_duration": np.log((times_ns - starts) / NANOSECONDS_PER_SECOND + 0.001),
        "fast_messages": np.log1p(message_count),
        "fast_move_bp": move_in_basis_points(market.path, starts, times_ns),
        "fast_range_bp": (highs - lows) / lows * BASIS_POINTS,
    }
    return hide_unknown(features, is_known)


def sum_of_squared_seconds(path, times_ns, open_ns, seconds):
    """Sum of the squared moves of 1 second in the last seconds. The decisions are on whole seconds."""
    places = (times_ns - open_ns) // NANOSECONDS_PER_SECOND
    grid = open_ns + np.arange(int(places[-1]) + 1) * NANOSECONDS_PER_SECOND
    squares = np.nan_to_num(np.diff(path.mid_at(grid)) ** 2)
    totals = np.concatenate([[0.0], np.cumsum(squares)])
    return totals[places] - totals[np.maximum(places - seconds, 0)]


def slow_features(market, times_ns, open_ns):
    """The older past, from 10 seconds to 30 minutes. NaN when the session is too young.

    After a broken Sunday, the data starts 1 or 2 hours after the open: the age is counted from there.
    """
    data_start_ns = max(open_ns, int(market.message_ts_ns[0]))
    elapsed_seconds = (times_ns - data_start_ns) // NANOSECONDS_PER_SECOND
    # + 1: what arrived exactly at the start belongs to the time before the window.
    starts_by_window = [times_ns - seconds * NANOSECONDS_PER_SECOND + 1 for seconds in SLOW_SECONDS]
    ofi_shares = ofi_share(market, starts_by_window, times_ns)
    features = {}
    for seconds, starts, ofi in zip(SLOW_SECONDS, starts_by_window, ofi_shares):
        window = {
            "move_bp_" + str(seconds): move_in_basis_points(market.path, starts, times_ns),
            "ofi_" + str(seconds): ofi,
            "flow_contracts_" + str(seconds): flow_contracts(market.trades, starts, times_ns)[0],
        }
        features.update(hide_unknown(window, elapsed_seconds >= seconds))
    compared = compare_with_reference(market, times_ns, open_ns)
    features.update(hide_unknown(compared, elapsed_seconds >= REFERENCE_SECONDS))
    return features


def compare_with_reference(market, times_ns, open_ns):
    """The last minutes against the last 30 minutes. Ratios: 1 = the same as the last 30 minutes."""
    features = {}
    reference = sum_of_squared_seconds(market.path, times_ns, open_ns, REFERENCE_SECONDS) / REFERENCE_SECONDS
    for seconds in VOLATILITY_SECONDS:
        recent = sum_of_squared_seconds(market.path, times_ns, open_ns, seconds) / seconds
        ratio = np.divide(recent, reference, out=np.full(len(recent), np.nan), where=reference > 0)
        features["volatility_ratio_" + str(seconds)] = np.sqrt(ratio)
    ones = np.ones(len(market.message_ts_ns), dtype=np.int8)
    reference_starts = times_ns - REFERENCE_SECONDS * NANOSECONDS_PER_SECOND + 1
    reference_rate = sum_between(market.message_ts_ns, ones, reference_starts, times_ns) / REFERENCE_SECONDS
    for seconds in ACTIVITY_SECONDS:
        starts = times_ns - seconds * NANOSECONDS_PER_SECOND + 1
        rate = sum_between(market.message_ts_ns, ones, starts, times_ns) / seconds
        features["activity_ratio_" + str(seconds)] = np.divide(
            rate, reference_rate, out=np.full(len(rate), np.nan), where=reference_rate > 0)
    highs, lows = market.path.high_low_between(reference_starts - 1, times_ns)
    middle_distance = 2 * market.path.mid_at(times_ns) - highs - lows
    features["place_in_range"] = signed_share(middle_distance, highs - lows)
    return features
