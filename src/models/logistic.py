"""Logistic regression with 3 classes: down, neither, up.

It is the simple reference: each feature pushes the probabilities in one direction, always the
same. Example: if the flow of the buyers has a weight of 0.3, a flow of +1 multiplies the odds of
"up" by exp(0.3) = 1.35. It cannot learn "the flow matters only when the spread is small".
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features.feature_sets import mirror_matrix

DOWN, NEITHER, UP = 0, 1, 2            # columns of the probabilities
LARGEST_VALUE = 5.0                    # in standard deviations
MINUTES_PER_DAY = 24 * 60
TOLERANCE = 1e-7                       # precise enough to give the same trades on every machine
LOG_FEATURES = ["spread_ticks", "other_spread_ticks", "barrier_ticks"]


def to_classes(labels):
    """-1, 0, 1 gives 0, 1, 2."""
    return np.asarray(labels).astype(np.int64) + 1


def add_mirror_rows(names, matrix, classes):
    """Copies each row with up and down exchanged."""
    return np.concatenate([matrix, mirror_matrix(names, matrix)]), np.concatenate([classes, 2 - classes])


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


class LogisticModel:
    """The model of one version, for one penalty."""

    def __init__(self, names, scaler, regression):
        self.names = names
        self.scaler = scaler
        self.regression = regression

    def predict(self, matrix):
        """Probabilities of down, neither and up."""
        return self.regression.predict_proba(self.scaler.transform(prepare_for_a_line(self.names, matrix)))


def fit_on_rows(names, rows, classes, penalties):
    """Fits one model per penalty. The rows already contain the mirror rows. Returns penalty -> model."""
    prepared = prepare_for_a_line(names, rows).astype(np.float64)
    scaler = Scaler(prepared)
    scaled = scaler.transform(prepared)
    models = {}
    for penalty in penalties:
        # scikit-learn uses the sum of the losses, so the penalty is multiplied by the number of rows.
        regression = LogisticRegression(alpha=penalty * len(scaled), max_iter=5000, tol=TOLERANCE)
        regression.fit(scaled, classes)
        models[penalty] = LogisticModel(names, scaler, regression)
    return models


def fit_logistic_models(names, matrix, classes, penalties):
    """Fits one model per penalty, on the training rows and their mirror. Returns penalty -> model."""
    all_rows, all_classes = add_mirror_rows(names, matrix, classes)
    return fit_on_rows(names, all_rows, all_classes, penalties)
