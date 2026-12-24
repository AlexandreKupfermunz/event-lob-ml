"""Tests of the data of the fine-tuning, without PyTorch."""

import numpy as np
import pytest

from src.training.decision_day import DecisionDay, draw_examples, fit_scalers, scale_features


def build_day(times_10, times_60):
    """A day with 2 features. Feature 0 = time, feature 1 = horizon."""
    day = DecisionDay.__new__(DecisionDay)
    day.session_name = "2025-02-03"
    day.horizons = [10, 60]
    day.times = {10: np.array(times_10), 60: np.array(times_60)}
    day.classes = {10: np.array(times_10) % 3, 60: (np.array(times_60) + 1) % 3}
    day.features = {horizon: np.stack([times, np.full(len(times), horizon)], axis=1).astype(float)
                    for horizon, times in day.times.items()}
    return day


def test_only_decisions_with_the_two_labels():
    """The end of the session has no label at 1 min."""
    day = build_day([1, 2, 3, 4, 5], [1, 2, 3])
    assert day.common_times().tolist() == [1, 2, 3]
    classes, features = day.take(np.array([2, 3]))
    assert classes.tolist() == [[2, 0], [0, 1]]
    assert features[0].tolist() == [[2, 10], [2, 60]]
    with pytest.raises(ValueError):
        day.take(np.array([4]))


def test_scalers_use_the_training_days_only():
    """Mean 0 on the training days. A constant feature gives 0."""
    day = build_day([1, 2, 3, 4, 5], [1, 2, 3])
    scalers = fit_scalers([day])
    scaled = scale_features(scalers, day.take(day.common_times())[1])
    assert scaled.shape == (3, 2, 2)
    np.testing.assert_allclose(scaled[:, :, 0].mean(axis=0), 0, atol=1e-6)
    assert (scaled[:, :, 1] == 0).all()


def test_examples_of_a_pass():
    """Every fifth decision of each day, once normal and once mirrored. Another pass has another order."""
    examples = draw_examples([100, 53], 5, 1, 0)
    assert len(np.unique(examples, axis=0)) == len(examples)
    for day in [0, 1]:
        for is_mirrored in [0, 1]:
            chosen = np.sort(examples[(examples[:, 0] == day) & (examples[:, 1] == is_mirrored), 2])
            assert (np.diff(chosen) == 5).all()
            assert chosen[0] < 5
    assert np.array_equal(examples, draw_examples([100, 53], 5, 1, 0))
    assert not np.array_equal(examples[:10], draw_examples([100, 53], 5, 1, 1)[:10])
