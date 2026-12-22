"""Histograms that can be added block by block and session by session.

They keep the whole distribution in little memory, so no block of data is kept.
"""

import numpy as np

BINS_PER_DECADE = 100
DECADES = 14                  # from 1 ns to more than one day


def count_values(groups, values, group_count, value_count):
    """Counts each whole value in each group. Too large values go to the last column.

    Returns an array [group, value].
    """
    values = np.minimum(values.astype(np.int64), value_count - 1)
    keys = groups.astype(np.int64) * value_count + values
    counts = np.bincount(keys, minlength=group_count * value_count)
    return counts.reshape(group_count, value_count)


def to_log_bins(durations_ns):
    """Bin of each duration. Bin 0 is for 0 ns. A bin is about 2.3% wide."""
    bins = np.zeros(len(durations_ns), dtype=np.int64)
    is_positive = durations_ns > 0
    bins[is_positive] = 1 + np.floor(np.log10(durations_ns[is_positive]) * BINS_PER_DECADE).astype(np.int64)
    return bins


def log_bin_count():
    """Number of bins of `to_log_bins`."""
    return 1 + BINS_PER_DECADE * DECADES


def log_bin_centers():
    """Middle of each bin, in nanoseconds."""
    exponents = (np.arange(log_bin_count() - 1) + 0.5) / BINS_PER_DECADE
    return np.concatenate([[0.0], 10 ** exponents])


def histogram_quantile(weights, values, level):
    """Smallest value with at least `level` of the total weight at or below it."""
    total = np.sum(weights)
    if total == 0:
        return np.nan
    cumulated = np.cumsum(weights)
    position = int(np.searchsorted(cumulated, level * total, side="left"))
    return float(values[position])


def histogram_mean(weights, values):
    """Mean of the values, with their weights."""
    total = np.sum(weights)
    if total == 0:
        return np.nan
    return float(np.sum(weights * values) / total)
