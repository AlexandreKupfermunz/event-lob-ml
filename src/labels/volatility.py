"""How far should the price move during the next horizon? Uses the past only.

Two parts:
1. The profile: usual shape of the day, fitted on the training sessions only. A value of 4 at
   9:30 means that the squared moves are 4 times larger than the average of the day.
2. The level: is today calm or nervous? Mean squared move of the last minutes, each one
   divided by the profile of its own time.

Example at 9:30. The last 30 minutes were calm: 2 ticks per 10 s, with a profile of 0.5.
Level = 2 x 2 / 0.5 = 8. The profile of the next minute is 4, so the expected squared move is
8 x 4 = 32 per 10 s, and 32 x 6 = 192 for 1 minute: about 14 ticks. Without the profile, we
would expect only 5 ticks, and the barriers would be much too close.

The profile of the next minute is not a look at the future: it is a habit, known in advance.
"""

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND

SMALLEST_SHAPE = 0.01


def squared_moves(path, open_ns, close_ns, step_seconds):
    """Squared moves of the mid price, one every step from the open. NaN when it is unknown."""
    times = np.arange(open_ns, close_ns + 1, step_seconds * NANOSECONDS_PER_SECOND)
    return np.diff(path.mid_at(times)) ** 2


class DayProfile:
    """Usual shape of the squared moves during the session. Its mean is 1."""

    def __init__(self, shape, bin_seconds):
        self.shape = np.asarray(shape, dtype=np.float64)
        self.bin_seconds = bin_seconds
        self.total_until_bin = np.concatenate([[0.0], np.cumsum(self.shape) * bin_seconds])

    def at(self, seconds):
        """Profile at some seconds after the open."""
        return self.shape[np.asarray(seconds) // self.bin_seconds]

    def mean_between(self, start_seconds, end_seconds):
        """Mean of the profile between two times, in seconds after the open."""
        bounds = np.arange(len(self.total_until_bin)) * self.bin_seconds
        total = np.interp(end_seconds, bounds, self.total_until_bin)
        total = total - np.interp(start_seconds, bounds, self.total_until_bin)
        return total / (np.asarray(end_seconds) - np.asarray(start_seconds))


def flat_profile(session_seconds, bin_seconds):
    """A day without any shape. Used to measure what the profile brings."""
    return DayProfile(np.ones(session_seconds // bin_seconds), bin_seconds)


def fit_profile(squares_by_session, step_seconds, bin_seconds):
    """Fits the profile on the training sessions.

    Each session is first divided by its own mean, so a nervous day does not weigh more. Then
    the median of the sessions is used, so one exceptional event does not make a habit.

    A week with a broken Sunday has no data in the first hours of Monday. These parts of the day
    come from the other sessions only. The mean of each session uses the parts that all of them have.
    """
    moves_per_bin = bin_seconds // step_seconds
    sessions = [squares.reshape(-1, moves_per_bin) for squares in squares_by_session]
    is_known = np.array([np.isfinite(moves).any(axis=1) for moves in sessions])
    if not is_known.any(axis=0).all():
        raise ValueError("A part of the day has no data in any training session")
    is_common = is_known.all(axis=0)
    shapes = np.full(is_known.shape, np.nan)
    for number, moves in enumerate(sessions):
        bin_means = np.nanmean(moves[is_known[number]], axis=1)
        shapes[number, is_known[number]] = bin_means / np.nanmean(moves[is_common].ravel())
    shape = np.maximum(np.nanmedian(shapes, axis=0), SMALLEST_SHAPE)
    return DayProfile(shape / np.mean(shape), bin_seconds)


class VolatilityForecast:
    """Expected size of the move (standard deviation, in ticks) of one session."""

    def __init__(self, squares, profile, open_ns, step_seconds, lookback_seconds, minimum_seconds):
        self.profile = profile
        self.open_ns = open_ns
        self.step_seconds = step_seconds
        self.lookback_moves = lookback_seconds // step_seconds
        self.minimum_moves = minimum_seconds // step_seconds
        move_seconds = np.arange(len(squares)) * step_seconds
        without_shape = squares / profile.at(move_seconds)
        is_known = np.isfinite(without_shape)
        self.sums = np.concatenate([[0.0], np.cumsum(np.where(is_known, without_shape, 0.0))])
        self.counts = np.concatenate([[0], np.cumsum(is_known)])

    def level(self, times_ns):
        """Mean squared move of the recent past, without the shape of the day.

        Only finished moves are used. NaN when the past is too short.
        """
        seconds = (np.asarray(times_ns) - self.open_ns) // NANOSECONDS_PER_SECOND
        last = seconds // self.step_seconds
        first = np.maximum(last - self.lookback_moves, 0)
        counts = self.counts[last] - self.counts[first]
        sums = self.sums[last] - self.sums[first]
        is_enough = counts >= self.minimum_moves
        return np.where(is_enough, sums / np.maximum(counts, 1), np.nan)

    def expected_move(self, times_ns, horizon_seconds):
        """Standard deviation expected for the next horizon, in ticks."""
        seconds = (np.asarray(times_ns) - self.open_ns) / NANOSECONDS_PER_SECOND
        shape = self.profile.mean_between(seconds, seconds + horizon_seconds)
        step_count = horizon_seconds / self.step_seconds
        return np.sqrt(self.level(times_ns) * shape * step_count)
