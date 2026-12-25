"""Counts of the labels for the report: one group per session, window, horizon and width."""

import numpy as np

from src.eda.day_windows import label_times

COLUMNS = ["rows", "up", "down", "barrier", "exit_move", "cost", "narrow", "size"]


class LabelStats:
    """Sums over the labels of each group. Means are computed only at the end."""

    def __init__(self):
        self.sums = {}

    def add(self, market, session_name, windows, decisions, barrier_multiple, labels, commission):
        """Adds the labels of one session, one horizon and one barrier width."""
        costs = (decisions.spreads + labels["exit_spread_ticks"]) / 2 + commission
        values = np.stack([
            np.ones(len(costs)),
            labels["label"] == 1,
            labels["label"] == -1,
            labels["barrier_ticks"],
            np.abs(labels["exit_move_ticks"]),
            costs,
            labels["barrier_ticks"] < 2 * costs,
            decisions.future_volatility,
        ])
        places = label_times(decisions.times_ns, windows)
        for place, window in enumerate(windows):
            key = (market, session_name, window.name, decisions.horizon_seconds, barrier_multiple)
            self.sums[key] = np.sum(values[:, places == place], axis=1)

    def select(self, market, sessions, window_names, horizon, barrier_multiple):
        """Means of a group: a dictionary, plus the break-even rate."""
        total = np.zeros(len(COLUMNS))
        for session_name in sessions:
            for window_name in window_names:
                total = total + self.sums[(market, session_name, window_name, horizon, barrier_multiple)]
        row_count = total[0]
        means = {"rows": row_count}
        for number, name in enumerate(COLUMNS[1:], start=1):
            if row_count == 0:
                means[name] = np.nan
            else:
                means[name] = total[number] / row_count
        means["neither"] = 1 - means["up"] - means["down"]
        means["break_even"] = break_even_of_means(means["exit_move"], means["cost"])
        return means


def break_even_of_means(mean_exit_move, mean_cost):
    """Share of right directions needed if every decision is traded until its exit.

    Same formula as phase 4, with the move until the exit instead of the move of the horizon.
    """
    if not mean_exit_move > 0:
        return np.nan
    return 0.5 + mean_cost / (2 * mean_exit_move)


class CalibrationStats:
    """Is the expected move right? Compares it with the real move, with and without the profile.

    Ratio = root of the mean of (real move / expected move) squared. 1 = right size.
    2 = the real moves are twice as large as expected: the barriers are too close.
    """

    def __init__(self):
        self.sums = {}

    def add(self, key, moves, expected_moves):
        """Adds the decisions of one group."""
        is_known = np.isfinite(moves) & (expected_moves > 0)
        squares = (moves[is_known] / expected_moves[is_known]) ** 2
        total, count = self.sums.get(key, (0.0, 0))
        self.sums[key] = (total + float(np.sum(squares)), count + len(squares))

    def ratio(self, key):
        """Ratio of one group."""
        total, count = self.sums.get(key, (0.0, 0))
        if count == 0:
            return np.nan
        return np.sqrt(total / count)
