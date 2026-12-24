"""Classes and inputs shared by the logistic regression and the fine-tuned transformer.

No scikit-learn here: on the Mac, it can block PyTorch.
"""

import numpy as np

DOWN, NEITHER, UP = 0, 1, 2            # columns of the probabilities
LARGEST_VALUE = 5.0                    # in standard deviations
MINUTES_PER_DAY = 24 * 60
LOG_FEATURES = ["spread_ticks", "other_spread_ticks", "barrier_ticks"]


def to_classes(labels):
    """-1, 0, 1 gives 0, 1, 2."""
    return np.asarray(labels).astype(np.int64) + 1


def prepare_for_a_line(names, matrix):
    """Changes the few features that a straight line cannot use well."""
    result = np.column_stack([matrix, np.zeros(len(matrix), dtype=np.float32)])
    for place, name in enumerate(names):
        if name in LOG_FEATURES:
            result[:, place] = np.log(matrix[:, place])
        elif name == "minutes_since_open":
            angles = 2 * np.pi * matrix[:, place] / MINUTES_PER_DAY
            result[:, place] = np.sin(angles)
            result[:, -1] = np.cos(angles)
    return result


class Scaler:
    """Centers and scales each feature. The means come from the training rows only."""

    def __init__(self, matrix):
        self.means = np.nanmean(matrix, axis=0, dtype=np.float64)
        deviations = np.nanstd(matrix, axis=0, dtype=np.float64)
        # A constant feature (the calendar this week) gives 0 everywhere, also on the test.
        self.is_constant = deviations < 1e-6
        self.deviations = np.where(self.is_constant, 1.0, deviations)

    def transform(self, matrix):
        """An empty value becomes 0, the mean."""
        scaled = (matrix - self.means) / self.deviations
        scaled[:, self.is_constant] = 0
        return np.clip(np.nan_to_num(scaled, nan=0.0), -LARGEST_VALUE, LARGEST_VALUE)
