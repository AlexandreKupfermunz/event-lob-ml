"""Adds the lives and the stays of the orders of every session, as histograms."""

import numpy as np

from src.eda.day_windows import OUTSIDE
from src.eda.histograms import count_values, log_bin_count, to_log_bins
from src.eda.order_life import ALIVE, ENDINGS, measure_orders
from src.eda.order_rows import group_by_order, read_order_rows
from src.events.merged_schema import NO_VALUE

MODIFICATION_LIMITS = [0, 1, 2, 6, 21]          # groups: 0, 1, 2 to 5, 6 to 20, more


def group_names(limits, below=None):
    """Names of the groups between the limits: [0, 1, 2, 6] gives 0, 1, 2 to 5, more than 5."""
    names = []
    if below is not None:
        names.append(below)
    for number in range(len(limits) - 1):
        last = limits[number + 1] - 1
        if last == limits[number]:
            names.append(str(last))
        else:
            names.append(str(limits[number]) + " to " + str(last))
    names.append("more than " + str(limits[-1] - 1))
    return names


class SpanCounts:
    """Histogram of the durations: [session, market, window, distance, ending, bin]."""

    def __init__(self, session_count, market_count, window_count, distance_limits):
        self.distance_limits = distance_limits
        self.durations = np.zeros((session_count, market_count, window_count, len(distance_limits) + 1,
                                   len(ENDINGS), log_bin_count()), np.int64)
        self.without_start = np.zeros((session_count, market_count), np.int64)
        self.outside_hours = np.zeros((session_count, market_count), np.int64)
        self.without_distance = np.zeros((session_count, market_count), np.int64)

    def add(self, number, market, spans):
        """Adds the spans of one session. A span without a known start is only counted."""
        is_outside = spans.has_start & (spans.window == OUTSIDE)
        is_inside = spans.has_start & (spans.window != OUTSIDE)
        has_distance = spans.distance != NO_VALUE
        self.without_start[number, market] += np.count_nonzero(~spans.has_start)
        self.outside_hours[number, market] += np.count_nonzero(is_outside)
        self.without_distance[number, market] += np.count_nonzero(is_inside & ~has_distance)
        kept = is_inside & has_distance
        places = np.searchsorted(self.distance_limits, spans.distance[kept], side="right")
        shape = self.durations.shape[2:]
        groups = (spans.window[kept].astype(np.int64) * shape[1] + places) * shape[2] + spans.ending[kept]
        durations = spans.duration_ns[kept]
        durations[spans.ending[kept] == ALIVE] = 0      # the end is unknown: only the count is used
        counts = count_values(groups, to_log_bins(durations), shape[0] * shape[1] * shape[2], shape[3])
        self.durations[number, market] += counts.reshape(shape)


class OrderStats:
    """Lives, stays and modifications of the orders of all the sessions."""

    def __init__(self, session_count, market_count, window_count, distance_limits):
        shape = (session_count, market_count, window_count, distance_limits)
        self.lives = SpanCounts(*shape)
        self.stays = SpanCounts(*shape)
        self.distance_names = group_names(distance_limits, below="better than the best")
        self.modification_names = group_names(MODIFICATION_LIMITS)
        group_count = len(MODIFICATION_LIMITS)
        self.modified_orders = np.zeros((session_count, market_count, group_count), np.int64)
        self.modifications = np.zeros((session_count, market_count, group_count), np.int64)

    def add_session(self, number, market, path, symbol, symbol_codes, windows, block_rows):
        """Reads one market of one merged file."""
        rows = group_by_order(read_order_rows(path, symbol, symbol_codes, windows, block_rows))
        lives, stays, modification_counts = measure_orders(rows, windows[-1].end_ns)
        self.lives.add(number, market, lives)
        self.stays.add(number, market, stays)
        groups = np.searchsorted(MODIFICATION_LIMITS, modification_counts, side="right") - 1
        group_count = len(MODIFICATION_LIMITS)
        self.modified_orders[number, market] += np.bincount(groups, minlength=group_count)
        totals = np.bincount(groups, weights=modification_counts, minlength=group_count)
        self.modifications[number, market] += totals.astype(np.int64)
