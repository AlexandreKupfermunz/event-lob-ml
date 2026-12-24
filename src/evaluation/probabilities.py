"""How good are the probabilities?

Log loss of one decision = -log(probability given to what really happened). Example: up happens.
A model that said 50% pays 0.69, a model that said 38% pays 0.97.

It is cut in two parts that add up exactly:
- size: was the barrier touched or not?
- direction: when it was touched, up or down?
Example: P(up) = 0.40, P(down) = 0.35, up happens. Size: -log(0.75) = 0.29. Direction:
-log(0.40 / 0.75) = 0.63. Sum: 0.92 = -log(0.40).
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from src.models.decision_inputs import DOWN, NEITHER, UP

SMALLEST_PROBABILITY = 1e-12


def naive_probabilities(training_classes, row_count):
    """Always the frequencies of the training days."""
    frequencies = np.bincount(training_classes, minlength=3) / len(training_classes)
    return np.tile(frequencies, (row_count, 1))


def split_log_loss(probabilities, classes):
    """Returns (size part, direction part), one value per decision."""
    probabilities = np.maximum(probabilities, SMALLEST_PROBABILITY)
    is_touched = classes != NEITHER
    touched = probabilities[:, DOWN] + probabilities[:, UP]
    size_loss = -np.log(np.where(is_touched, touched, probabilities[:, NEITHER]))
    chosen = np.where(classes == UP, probabilities[:, UP], probabilities[:, DOWN])
    direction_loss = np.where(is_touched, -np.log(chosen / touched), 0.0)
    return size_loss, direction_loss


def mean_log_loss(probabilities, classes):
    """Mean log loss of the 3 classes."""
    size_loss, direction_loss = split_log_loss(probabilities, classes)
    return float(np.mean(size_loss + direction_loss))


def auc_scores(probabilities, classes):
    """Returns (AUC of the size, AUC of the direction when a barrier is touched). 0.5 = chance."""
    is_touched = classes != NEITHER
    size_auc = roc_auc_score(is_touched, 1 - probabilities[:, NEITHER])
    up_share = probabilities[:, UP] / (probabilities[:, UP] + probabilities[:, DOWN])
    direction_auc = roc_auc_score(classes[is_touched] == UP, up_share[is_touched])
    return float(size_auc), float(direction_auc)
