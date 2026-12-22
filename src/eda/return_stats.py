"""Shape of the returns: tails, memory, and link between NQ and ES in the SAME window.

A correlation in the same window is not a prediction. Lead-lag is another part of phase 4.
"""

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND
from src.eda.quotes import to_basis_points


def sample_returns(quotes, start_ns, end_ns, step_seconds):
    """Returns in basis points, one every step. NaN when a quote is missing."""
    times = np.arange(start_ns, end_ns + 1, step_seconds * NANOSECONDS_PER_SECOND)
    mids, _ = quotes.sample(times)
    return to_basis_points(mids)


def join_sessions(parts):
    """Joins the returns of several sessions, with a NaN between two sessions.

    So the last return of a day is never compared with the first one of the next day.
    """
    joined = []
    for part in parts:
        joined.append(part)
        joined.append([np.nan])
    return np.concatenate(joined)


def excess_kurtosis(returns):
    """0 for a normal law. A large value means fat tails: rare but very large moves."""
    known = returns[np.isfinite(returns)]
    centered = known - np.mean(known)
    variance = np.mean(centered ** 2)
    if variance == 0:
        return np.nan
    return float(np.mean(centered ** 4) / variance ** 2 - 3)


def correlation(first, second):
    """Correlation of two series, only where both are known."""
    is_known = np.isfinite(first) & np.isfinite(second)
    first = first[is_known]
    second = second[is_known]
    if len(first) < 3 or np.std(first) == 0 or np.std(second) == 0:
        return np.nan
    return float(np.corrcoef(first, second)[0, 1])


def autocorrelation(returns):
    """Correlation of each return with the one just before."""
    return correlation(returns[:-1], returns[1:])


def minute_volatility(quotes, start_ns, end_ns, step_seconds):
    """Realized volatility of each minute, in basis points: root of the sum of squared moves."""
    returns = sample_returns(quotes, start_ns, end_ns, step_seconds)
    steps_per_minute = 60 // step_seconds
    squares = (returns ** 2).reshape(-1, steps_per_minute)
    return np.sqrt(np.sum(squares, axis=1))
