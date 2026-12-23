"""Triple barrier labels: which limit is touched first, the top, the bottom or the time?

Example: the mid price is 86,000 ticks, the horizon is 1 minute and the barrier is 40 ticks.
- 86,040 is touched first: UP.
- 85,960 is touched first: DOWN.
- none of them after 60 seconds: NEITHER. The exit is then the price at the end.

The label uses the mid price. The two spreads are kept in their own columns, so the cost can
change (commission, broker) without computing the labels again:
cost of a taker = (spread at the entry + spread at the exit) / 2 + commission.

Not included: latency, and the risk that the price moves before our order arrives.
"""

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND
from src.labels.price_path import NOT_FOUND

UP = 1
NEITHER = 0
DOWN = -1

MID_GRID = 0.5              # a mid price is on a tick or between two ticks
SMALLEST_BARRIER = 1.0      # ticks


def build_decision_times(session, horizon_seconds, interval_seconds):
    """One decision every interval. The end of the horizon stays before the close.

    So a label never crosses the close, and two sessions never share a label.
    """
    horizon_ns = horizon_seconds * NANOSECONDS_PER_SECOND
    interval_ns = interval_seconds * NANOSECONDS_PER_SECOND
    return np.arange(session.open_ns, session.close_ns - horizon_ns + 1, interval_ns)


def round_barriers(barriers):
    """Rounds up to the next possible mid price. Never below 1 tick."""
    rounded = np.ceil(barriers / MID_GRID) * MID_GRID
    return np.maximum(rounded, SMALLEST_BARRIER)


def realized_volatility(path, times_ns, horizon_seconds):
    """Label of size: root of the sum of the squared moves of 1 second during the horizon."""
    first_ns = times_ns[0]
    offsets = (times_ns - first_ns) // NANOSECONDS_PER_SECOND
    second_count = int(offsets[-1]) + horizon_seconds
    seconds = first_ns + np.arange(second_count + 1) * NANOSECONDS_PER_SECOND
    squares = np.nan_to_num(np.diff(path.mid_at(seconds)) ** 2)
    sums = np.concatenate([[0.0], np.cumsum(squares)])
    return np.sqrt(sums[offsets + horizon_seconds] - sums[offsets])


class Decisions:
    """The decision times of one horizon that can have a label, with what is known at each one."""

    def __init__(self, quotes, path, forecast, session, horizon_seconds, interval_seconds):
        horizon_ns = horizon_seconds * NANOSECONDS_PER_SECOND
        times = build_decision_times(session, horizon_seconds, interval_seconds)
        mids, spreads = quotes.sample(times)
        end_mids, end_spreads = quotes.sample(times + horizon_ns)
        expected = forecast.expected_move(times, horizon_seconds)
        has_quotes = np.isfinite(mids) & np.isfinite(end_mids)
        is_usable = has_quotes & np.isfinite(expected)

        self.horizon_seconds = horizon_seconds
        self.no_quote_count = int(np.count_nonzero(~has_quotes))
        self.short_past_count = int(np.count_nonzero(has_quotes & ~is_usable))
        self.times_ns = times[is_usable]
        self.end_ns = self.times_ns + horizon_ns
        self.mids = mids[is_usable]
        self.spreads = spreads[is_usable]
        self.expected_moves = expected[is_usable]
        self.end_moves = end_mids[is_usable] - self.mids
        self.end_spreads = end_spreads[is_usable]
        self.future_volatility = realized_volatility(path, times, horizon_seconds)[is_usable]


def label_decisions(path, decisions, barrier_multiple):
    """Labels of one horizon and one barrier width. Returns a dictionary of columns."""
    barriers = round_barriers(barrier_multiple * decisions.expected_moves)
    up_rows, down_rows = path.first_touch(decisions.times_ns, decisions.mids, barriers)
    up_times = find_touch_times(path, up_rows)
    down_times = find_touch_times(path, down_rows)
    is_up = (up_times <= decisions.end_ns) & (up_times < down_times)
    is_down = (down_times <= decisions.end_ns) & (down_times < up_times)

    labels = np.full(len(barriers), NEITHER, dtype=np.int8)
    exit_times = decisions.end_ns.copy()
    exit_moves = decisions.end_moves.copy()
    exit_spreads = decisions.end_spreads.copy()
    for label, is_touched, rows in [(UP, is_up, up_rows), (DOWN, is_down, down_rows)]:
        touched_rows = rows[is_touched]
        labels[is_touched] = label
        exit_times[is_touched] = path.ts_ns[touched_rows]
        exit_moves[is_touched] = path.mid[touched_rows] - decisions.mids[is_touched]
        exit_spreads[is_touched] = path.spread[touched_rows]
    return {
        "barrier_ticks": barriers,
        "label": labels,
        "exit_ts_ns": exit_times,
        "exit_move_ticks": exit_moves,
        "exit_spread_ticks": exit_spreads,
    }


def find_touch_times(path, rows):
    """Time of each touch. A barrier that is never touched gets the largest possible time."""
    never = np.iinfo(np.int64).max
    return np.where(rows == NOT_FOUND, never, path.ts_ns[rows])
