"""The simplest way to learn during the week: the frozen model, with its size corrected. No PyTorch here.

The frozen model can be wrong in one simple way: the market moves more than usual, and P(neither) is too high all
the time. Two numbers can correct it. With s = log(P(touched) / P(neither)):
    corrected s = slope x s + shift
They are fitted before each slot on the decisions of the week with a known answer. Up against down does not change.
So `continuous` must beat this version to show that it learns more than the level of the volatility.
"""

import numpy as np

from src.models.decision_inputs import DOWN, NEITHER, UP

SMALLEST = 1e-6
PRIOR_DECISIONS = 200                  # strength of the start (slope 1, shift 0), in number of decisions
NEWTON_STEPS = 20


def size_scores(probabilities):
    """log(P(touched) / P(neither))."""
    neither = np.clip(probabilities[:, NEITHER], SMALLEST, 1 - SMALLEST)
    return np.log((1 - neither) / neither)


def fit_correction(scores, is_touched):
    """Slope and shift with the lowest log loss, pulled towards 1 and 0 when there are few decisions."""
    inputs = np.stack([scores, np.ones(len(scores))], axis=1)
    start = np.array([1.0, 0.0])
    values = start.copy()
    for _ in range(NEWTON_STEPS):
        touched = 1 / (1 + np.exp(-inputs @ values))
        gradient = inputs.T @ (touched - is_touched) + PRIOR_DECISIONS / 4 * (values - start)
        curvature = (inputs * (touched * (1 - touched))[:, np.newaxis]).T @ inputs + PRIOR_DECISIONS / 4 * np.eye(2)
        values = values - np.linalg.solve(curvature, gradient)
    return values


def apply_correction(probabilities, values):
    """The same up / down share, with the corrected size."""
    touched = 1 / (1 + np.exp(-(values[0] * size_scores(probabilities) + values[1])))
    up_share = probabilities[:, UP] / (probabilities[:, UP] + probabilities[:, DOWN])
    result = np.empty_like(probabilities)
    result[:, NEITHER] = 1 - touched
    result[:, UP] = touched * up_share
    result[:, DOWN] = touched * (1 - up_share)
    return result


def recalibrate_week(times_ns, probabilities, classes, horizon_seconds, slot_seconds):
    """Corrects each slot with the decisions of the same week whose answer was known at its start."""
    result = probabilities.copy()
    slots = times_ns // (slot_seconds * 1_000_000_000)
    scores = size_scores(probabilities)
    for slot in np.unique(slots):
        start_ns = slot * slot_seconds * 1_000_000_000
        is_known = times_ns + horizon_seconds * 1_000_000_000 <= start_ns
        if np.any(is_known):
            values = fit_correction(scores[is_known], classes[is_known] != NEITHER)
            chosen = slots == slot
            result[chosen] = apply_correction(probabilities[chosen], values)
    return result
