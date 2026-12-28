"""The 5 versions of phase 6, built from the same feature file.

0 = base (time, calendar, spread, barrier)
1 = base + last 2048 messages of the target market
2 = 1 + slow past of the target market
3 = 1 + the other market during the same time as the 2048 messages
4 = 2 + 3 + slow past of the other market

Two more versions for phase 9 on several weeks (they need the files of price_features.py):
5 = 3 + the last 10 seconds of the target market
6 = 3 + the 10 levels of the book of the target market

A signed feature changes its sign when up and down are exchanged. This list is needed for the
mirror rows of the training set.
"""

import numpy as np

from src.eda.quotes import BASIS_POINTS
from src.features.window_features import ACTIVITY_SECONDS, SLOW_SECONDS, VOLATILITY_SECONDS

VERSIONS = [0, 1, 2, 3, 4]
GAP_SECONDS = [60, 300]
WITH_PAST = 5
WITH_LEVELS = 6
PAST_NAMES = ["move_10", "ofi_10", "flow_contracts_10", "past_messages", "past_range", "past_volatility"]
LEVEL_NAMES = ["level_{}_{}_{}".format(group, kind, level) for group in ["size", "count", "distance"]
               for level in range(10) for kind in ["gap", "sum"] if group != "distance" or level > 0]

BASE = ["minutes_since_open", "minutes_to_release", "minutes_since_release", "spread_ticks", "barrier_ticks"]

BOOK_SIGNED = ["size_imbalance_1", "size_imbalance_5", "order_imbalance_5", "gap_imbalance"]
FAST_SIGNED = ["fast_ofi", "fast_flow_contracts", "fast_flow_orders", "fast_flow_sweeps", "fast_net_added"]
FAST_COMMON = BOOK_SIGNED + ["depth_orders"] + FAST_SIGNED + ["fast_volume", "fast_move", "fast_range"]
SLOW_SIGNED = ["move_", "ofi_", "flow_contracts_"]


def list_slow_names():
    """Names of the slow features of one market."""
    names = []
    for prefix in SLOW_SIGNED:
        for seconds in SLOW_SECONDS:
            names.append(prefix + str(seconds))
    for seconds in VOLATILITY_SECONDS:
        names.append("volatility_ratio_" + str(seconds))
    for seconds in ACTIVITY_SECONDS:
        names.append("activity_ratio_" + str(seconds))
    names.append("place_in_range")
    return names


def add_prefix(prefix, names):
    """["ofi_60"] gives ["own_ofi_60"]."""
    return [prefix + name for name in names]


def list_features(version):
    """Names of the features of one version, in a fixed order."""
    names = list(BASE)
    if version >= 1:
        names += add_prefix("own_", FAST_COMMON + ["fast_duration"])
    if version == 2 or version == 4:
        names += add_prefix("own_", list_slow_names())
    if version in [3, 4, WITH_PAST, WITH_LEVELS]:
        names += add_prefix("other_", ["spread_ticks"] + FAST_COMMON + ["fast_messages"]) + ["gap_fast"]
    if version == 4:
        names += add_prefix("other_", list_slow_names())
        names += ["gap_" + str(seconds) for seconds in GAP_SECONDS]
    if version == WITH_PAST:
        names += add_prefix("own_", PAST_NAMES)
    if version == WITH_LEVELS:
        names += add_prefix("own_", LEVEL_NAMES)
    return names


def is_signed(name):
    """True if the feature changes its sign when up and down are exchanged."""
    if name.startswith("gap_"):
        return True
    short_name = name.removeprefix("own_").removeprefix("other_")
    if short_name in BOOK_SIGNED or short_name in FAST_SIGNED:
        return True
    if short_name.startswith("level_"):
        return "_gap_" in short_name
    if short_name == "fast_move" or short_name == "place_in_range":
        return True
    for prefix in SLOW_SIGNED:
        if short_name.startswith(prefix):
            return True
    return False


def knows_direction(version):
    """False if up and down are the same thing for this version: it has no signed feature."""
    for name in list_features(version):
        if is_signed(name):
            return True
    return False


def add_barrier_features(columns, barrier_ticks):
    """Divides the moves by the barrier of the target market, and compares the two markets.

    columns: name -> values of the feature file, for the rows of the labels.
    Example: a move of +5 bp with a barrier of 20 bp gives +0.25.
    """
    result = dict(columns)
    result["barrier_ticks"] = np.asarray(barrier_ticks, dtype=np.float64)
    barrier_bp = result["barrier_ticks"] / columns["mid_ticks"] * BASIS_POINTS
    for name, values in columns.items():
        if "_move_bp" in name or "_range_bp" in name:
            result[name.replace("_bp", "")] = values / barrier_bp
    result["gap_fast"] = result["own_fast_move"] - result["other_fast_move"]
    for seconds in GAP_SECONDS:
        name = "move_" + str(seconds)
        result["gap_" + str(seconds)] = result["own_" + name] - result["other_" + name]
    return result


def build_matrix(columns, version):
    """Returns (names, one row per decision and one column per feature)."""
    names = list_features(version)
    matrix = np.empty((len(columns["barrier_ticks"]), len(names)), dtype=np.float32)
    for place, name in enumerate(names):
        matrix[:, place] = columns[name]
    return names, matrix


def mirror_matrix(names, matrix):
    """The same rows with up and down exchanged."""
    result = matrix.copy()
    for place, name in enumerate(names):
        if is_signed(name):
            result[:, place] = -matrix[:, place]
    return result
