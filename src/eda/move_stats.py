"""How far does the price go in one horizon, and is it more than the cost?

Example: NQ moves by 11 ticks in 1 minute. The spread is 2 ticks at the start and 3 at the
end, and the commission is 1 tick. Cost = (2 + 3) / 2 + 1 = 3.5 ticks. A perfect forecast
gains 7.5 ticks. A coin flip loses 3.5 ticks on average.

The windows of one horizon never overlap, so one move is never counted twice.
"""

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND


def build_starts(window, horizon_seconds):
    """Start times: one every horizon, and the end stays inside the window."""
    horizon_ns = horizon_seconds * NANOSECONDS_PER_SECOND
    count = (window.end_ns - window.start_ns) // horizon_ns
    return window.start_ns + np.arange(count) * horizon_ns


def measure_moves(quotes, window, horizon_seconds, commission_ticks):
    """Size of the moves and cost of a taker round trip, in ticks.

    The entry pays half of the spread at the start, the exit half of the spread at the end.
    Returns (moves, costs, number of windows without a valid quote).
    """
    starts = build_starts(window, horizon_seconds)
    first_mids, first_spreads = quotes.sample(starts)
    last_mids, last_spreads = quotes.sample(starts + horizon_seconds * NANOSECONDS_PER_SECOND)
    moves = np.abs(last_mids - first_mids)
    costs = (first_spreads + last_spreads) / 2 + commission_ticks
    is_known = np.isfinite(moves)
    return moves[is_known], costs[is_known], int(np.count_nonzero(~is_known))


def break_even_rate(moves, costs):
    """Share of right directions needed to pay the costs, if every window is traded.

    Gain = (2p - 1) x mean move - mean cost = 0. It supposes that being right does not
    depend on the size of the move. Above 1, even a perfect forecast of all the windows loses.
    """
    if len(moves) == 0 or np.mean(moves) == 0:
        return np.nan
    return float(0.5 + np.mean(costs) / (2 * np.mean(moves)))


class MoveStats:
    """Keeps the moves and the costs of each session, market, window and horizon."""

    def __init__(self):
        self.moves = {}
        self.costs = {}
        self.missing = {}

    def add(self, session, market, window, horizon, result):
        """Adds the result of `measure_moves`."""
        key = (session, market, window, horizon)
        self.moves[key], self.costs[key], self.missing[key] = result

    def select(self, market, windows, horizon, sessions):
        """Joins the moves and the costs of several windows and sessions."""
        moves = []
        costs = []
        for session in sessions:
            for window in windows:
                moves.append(self.moves[(session, market, window, horizon)])
                costs.append(self.costs[(session, market, window, horizon)])
        return np.concatenate(moves), np.concatenate(costs)

    def missing_count(self, market, horizon):
        """Number of windows without a valid quote at the start or at the end."""
        total = 0
        for key, count in self.missing.items():
            if key[1] == market and key[3] == horizon:
                total = total + count
        return total
