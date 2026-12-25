"""Groups of whole numbers: candidate bounds, counts, and merging of the groups that are too small.

`upper_bounds` = [0, 5, 10] gives 4 groups: up to 0, 1 to 5, 6 to 10, more than 10.
"""

import numpy as np


def mirror_bounds(bounds):
    """Bounds on absolute values -> signed bounds. [0, 1] gives [-2, -1, 0, 1].

    The groups are then: up to -2, -1, 0, 1, 2 and more.
    """
    negative = [-bound - 1 for bound in reversed(bounds)]
    return negative + list(bounds)


def find_groups(upper_bounds, values):
    """Group of each value, from 0."""
    return np.searchsorted(np.array(upper_bounds, dtype=np.int64), values, side="left")


def count_groups(upper_bounds, values):
    """Number of values in each group."""
    return np.bincount(find_groups(upper_bounds, values), minlength=len(upper_bounds) + 1)


def merge_small_groups(upper_bounds, counts, min_count):
    """Merges the smallest group with its smaller neighbour, until every group is large enough.

    counts: array [group], or [week, group]. The size of a group is the one of its best week,
    so a group that is common in one week only is kept.
    """
    bounds = list(upper_bounds)
    counts = np.atleast_2d(np.array(counts))
    while counts.shape[1] > 1 and counts.max(axis=0).min() < min_count:
        sizes = counts.max(axis=0).tolist()
        place = sizes.index(min(sizes))
        if place == 0:
            neighbour = 1
        elif place == len(sizes) - 1:
            neighbour = place - 1
        elif sizes[place - 1] <= sizes[place + 1]:
            neighbour = place - 1
        else:
            neighbour = place + 1
        left = min(place, neighbour)
        counts[:, left] = counts[:, left] + counts[:, left + 1]
        counts = np.delete(counts, left + 1, axis=1)
        del bounds[left]
    return bounds


def merge_mirrored_groups(bounds, signed_counts, min_count):
    """Same merging on absolute values: the positive and the negative side keep the same bounds.

    The two sides are added, so a group needs twice the minimum. The centre is counted twice.
    """
    signed_counts = np.atleast_2d(np.array(signed_counts))
    return merge_small_groups(bounds, (signed_counts + signed_counts[:, ::-1])[:, len(bounds):], 2 * min_count)
