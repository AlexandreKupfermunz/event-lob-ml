"""Trades of the most confident decisions, after costs. One position at a time.

Confidence = |P(up) - P(down)|. The limit of the top 5% is measured on the validation day, so the
test day can give more or fewer than 5% of signals.
Example: signal at 10:00:00, exit at 10:00:40. The signals until 10:00:40 are ignored: they are the
same move, not new trades.
"""

import dataclasses

import numpy as np

from src.models.decision_inputs import DOWN, UP


@dataclasses.dataclass
class Trades:
    """One value per trade. Gains are in ticks, after costs."""

    times_ns: np.ndarray
    gains: np.ndarray
    costs: np.ndarray
    signal_count: int


def confidence_of(probabilities):
    """How much the model prefers one direction."""
    return np.abs(probabilities[:, UP] - probabilities[:, DOWN])


def confidence_limit(validation_probabilities, top_share):
    """The limit that keeps the top share of the validation decisions."""
    return float(np.quantile(confidence_of(validation_probabilities), 1 - top_share))


def pick_one_at_a_time(signal_rows, times_ns, exit_ns):
    """Rows of the trades: a signal is ignored until the exit of the trade before."""
    picked = []
    free_from = np.iinfo(np.int64).min
    for row in signal_rows:
        if times_ns[row] >= free_from:
            picked.append(row)
            free_from = exit_ns[row]
    return np.array(picked, dtype=np.int64)


def simulate_trades(probabilities, limit, times_ns, spreads, outcomes, commission_ticks):
    """Trades of one test day. Entry and exit cross half of the spread each."""
    signal_rows = np.flatnonzero(confidence_of(probabilities) >= limit)
    rows = pick_one_at_a_time(signal_rows, times_ns, outcomes["exit_ts_ns"])
    directions = np.where(probabilities[rows, UP] > probabilities[rows, DOWN], 1, -1)
    costs = (spreads[rows] + outcomes["exit_spread_ticks"][rows]) / 2 + commission_ticks
    gains = directions * outcomes["exit_move_ticks"][rows] - costs
    return Trades(times_ns[rows], gains.astype(np.float64), costs.astype(np.float64), len(signal_rows))
