"""Logistic regression with 3 classes: down, neither, up.

It is the simple reference: each feature pushes the probabilities in one direction, always the
same. Example: if the flow of the buyers has a weight of 0.3, a flow of +1 multiplies the odds of
"up" by exp(0.3) = 1.35. It cannot learn "the flow matters only when the spread is small".
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features.feature_sets import mirror_matrix
from src.models.decision_inputs import Scaler, prepare_for_a_line

TOLERANCE = 1e-7                       # precise enough to give the same trades on every machine


def add_mirror_rows(names, matrix, classes):
    """Copies each row with up and down exchanged."""
    return np.concatenate([matrix, mirror_matrix(names, matrix)]), np.concatenate([classes, 2 - classes])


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
