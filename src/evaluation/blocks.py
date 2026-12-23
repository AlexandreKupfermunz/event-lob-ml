"""Error intervals with blocks of time.

Two decisions 1 second apart have almost the same label: they are not two proofs. So we do not draw
decisions, we draw whole blocks of 15 minutes. Example: 2 days of 6 h 30 = 52 blocks. We draw 52
blocks with replacement, compute the mean, and repeat 10,000 times. The interval contains 95% of
these means.
"""

import numpy as np


def number_blocks(times_ns, block_seconds):
    """Number of the block of each decision. Two days never share a block."""
    return np.asarray(times_ns) // (block_seconds * 1_000_000_000)


def ratio_interval(numerators, denominators, blocks, draw_count, seed):
    """sum(numerators) / sum(denominators), with its 95% interval. Returns (value, low, high)."""
    if len(blocks) == 0:
        return np.nan, np.nan, np.nan
    places = np.unique(blocks, return_inverse=True)[1]
    top = np.bincount(places, weights=numerators)
    bottom = np.bincount(places, weights=denominators)
    value = np.sum(top) / np.sum(bottom)
    if len(top) < 2:
        return value, np.nan, np.nan
    draws = np.random.default_rng(seed).integers(0, len(top), (draw_count, len(top)))
    means = np.sum(top[draws], axis=1) / np.sum(bottom[draws], axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return value, low, high
