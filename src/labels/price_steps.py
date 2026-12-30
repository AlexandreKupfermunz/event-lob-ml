"""Cuts the path of the price after a decision into steps of a quarter of the barrier.

Lines are drawn at each quarter of the barrier: ... -2, -1, 0 (price of the decision), 1, 2 ...
A step = the next line that is touched. Line 4 = barrier up, line -4 = barrier down.

Example: price 86,000, barrier 16 ticks, so one line every 4 ticks.
    86,004 is touched, then 86,000, then 86,004.5: steps up, down, up. The last one goes 0.125 step too far.

For each step:
- its direction,
- its time, as a share of the time that is left before the horizon (always between 0 and 1),
- its overshoot: how far the price went past the line, in steps.
"""

import dataclasses

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND
from src.labels.price_path import NOT_FOUND
from src.labels.triple_barrier import DOWN, NEITHER, UP

LINES_TO_BARRIER = 4


@dataclasses.dataclass
class Steps:
    """The steps of many decisions, one decision after the other."""

    times_ns: np.ndarray          # one per decision
    counts: np.ndarray            # number of steps of each decision
    is_up: np.ndarray             # one per step, like the two next ones
    time_shares: np.ndarray
    overshoots: np.ndarray

    def last_lines(self):
        """Line of each decision after its last step."""
        moves = np.where(self.is_up, 1, -1)
        sums = np.concatenate([[0], np.cumsum(moves)])
        ends = np.cumsum(self.counts)
        return sums[ends] - sums[ends - self.counts]

    def labels(self):
        """The labels of the triple barrier, from the steps only."""
        lines = self.last_lines()
        labels = np.full(len(lines), NEITHER)
        labels[lines == LINES_TO_BARRIER] = UP
        labels[lines == -LINES_TO_BARRIER] = DOWN
        return labels


class _OpenPaths:
    """The decisions that are not finished yet, and where each one is."""

    def __init__(self, path, times_ns, horizon_ns):
        self.numbers = np.arange(len(times_ns))
        self.rows = np.searchsorted(path.ts_ns, times_ns, side="right")
        self.lines = np.zeros(len(times_ns), dtype=np.int64)
        self.last_ns = times_ns.copy()
        self.end_ns = times_ns + horizon_ns

    def keep(self, chosen):
        """Forgets the finished decisions."""
        for name in ["numbers", "rows", "lines", "last_ns", "end_ns"]:
            setattr(self, name, getattr(self, name)[chosen])


def find_steps(path, times_ns, mids, barriers, horizon_seconds):
    """All the steps between each decision and its horizon."""
    sizes = barriers / LINES_TO_BARRIER
    opened = _OpenPaths(path, times_ns, horizon_seconds * NANOSECONDS_PER_SECOND)
    rounds = []
    while len(opened.numbers) > 0:
        centers = mids[opened.numbers] + opened.lines * sizes[opened.numbers]
        up_rows, down_rows = path.first_touch_from(opened.rows, centers, sizes[opened.numbers])
        far = len(path.ts_ns)
        up_rows = np.where(up_rows == NOT_FOUND, far, up_rows)
        down_rows = np.where(down_rows == NOT_FOUND, far, down_rows)
        rows = np.minimum(up_rows, down_rows)
        touch_ns = path.ts_ns[np.minimum(rows, far - 1)]
        is_touched = (rows < far) & (touch_ns <= opened.end_ns)

        opened.keep(is_touched)
        rows = rows[is_touched]
        is_up = up_rows[is_touched] < down_rows[is_touched]
        moves = np.where(is_up, 1, -1)
        opened.lines = opened.lines + moves
        opened.rows = rows
        sizes_now = sizes[opened.numbers]
        distances = path.mid[rows] - (mids[opened.numbers] + opened.lines * sizes_now)
        rounds.append((opened.numbers, is_up, _share_of_time_left(opened, path.ts_ns[rows]),
                       moves * distances / sizes_now))
        opened.last_ns = path.ts_ns[rows]
        opened.keep(np.abs(opened.lines) < LINES_TO_BARRIER)
    return _put_in_order(times_ns, rounds)


def _share_of_time_left(opened, touch_ns):
    """0 = at once, 1 = exactly at the horizon."""
    left = opened.end_ns - opened.last_ns
    return (touch_ns - opened.last_ns) / np.maximum(left, 1)


def _put_in_order(times_ns, rounds):
    """The rounds have the first step of every decision, then the second one... Changed to decision by decision."""
    numbers = np.concatenate([part[0] for part in rounds])
    order = np.argsort(numbers, kind="stable")
    counts = np.bincount(numbers, minlength=len(times_ns))
    is_up, shares, overshoots = [np.concatenate([part[place] for part in rounds])[order] for place in [1, 2, 3]]
    return Steps(times_ns, counts, is_up, shares.astype(np.float32), overshoots.astype(np.float32))
