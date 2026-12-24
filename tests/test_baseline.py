"""Tests of the baseline: losses, intervals, trades and logistic regression."""

import numpy as np
import pytest

from src.evaluation.blocks import number_blocks, ratio_interval
from src.evaluation.probabilities import auc_scores, mean_log_loss, naive_probabilities, split_log_loss
from src.evaluation.trades import confidence_limit, pick_one_at_a_time, simulate_trades
from src.models.boosting import fit_boosting_models, smallest_leaf_rows
from src.models.decision_inputs import DOWN, NEITHER, UP, Scaler, to_classes
from src.models.logistic import add_mirror_rows, fit_logistic_models

SECOND = 1_000_000_000
NAMES = ["minutes_since_open", "spread_ticks", "barrier_ticks", "own_fast_ofi", "own_fast_volume"]


def random_matrix(row_count, seed=1):
    """Fake features in the order of NAMES."""
    generator = np.random.default_rng(seed)
    return np.column_stack([
        generator.uniform(0, 1380, row_count), generator.integers(1, 5, row_count),
        generator.uniform(5, 50, row_count), generator.normal(size=row_count), generator.normal(size=row_count),
    ]).astype(np.float32)


def test_log_loss_of_the_example():
    probabilities = np.array([[0.35, 0.25, 0.40], [0.35, 0.25, 0.40]])
    size, direction = split_log_loss(probabilities, np.array([UP, NEITHER]))
    assert size[0] == pytest.approx(-np.log(0.75))
    assert direction[0] == pytest.approx(-np.log(0.40 / 0.75))
    assert size[0] + direction[0] == pytest.approx(-np.log(0.40))
    assert size[1] == pytest.approx(-np.log(0.25))
    assert direction[1] == 0


def test_naive_model_and_classes():
    classes = to_classes(np.array([-1, 0, 1, 1], dtype=np.int8))
    assert classes.tolist() == [DOWN, NEITHER, UP, UP]
    assert naive_probabilities(classes, 2).tolist() == [[0.25, 0.25, 0.5]] * 2


def test_auc_of_a_perfect_and_of_an_empty_model():
    classes = np.array([DOWN, UP, NEITHER, UP])
    perfect = np.eye(3)[classes] * 0.9 + 0.03
    assert auc_scores(perfect, classes) == (1.0, 1.0)
    assert auc_scores(np.full((4, 3), 1 / 3), classes) == (0.5, 0.5)


def test_one_position_at_a_time():
    times = np.array([0, 10, 40, 50])
    exits = np.array([40, 70, 100, 110])
    # The signal at 10 is ignored. The one at 40 starts exactly at the exit.
    assert pick_one_at_a_time([0, 1, 2, 3], times, exits).tolist() == [0, 2]


def test_gain_after_costs():
    probabilities = np.array([[0.2, 0.2, 0.6], [0.6, 0.2, 0.2], [0.3, 0.4, 0.3]])
    outcomes = {
        "exit_ts_ns": np.array([1, 3, 5]), "exit_move_ticks": np.array([10.0, 4.0, 50.0]),
        "exit_spread_ticks": np.array([4.0, 2.0, 2.0]),
    }
    trades = simulate_trades(probabilities, 0.3, np.array([0, 2, 4]), np.array([2.0, 2.0, 2.0]), outcomes, 1.0)
    # Long: 10 - 3 - 1. Short during a rise: -4 - 2 - 1. The third one is not confident.
    assert trades.gains.tolist() == [6.0, -7.0]
    assert trades.costs.tolist() == [4.0, 3.0]
    assert trades.signal_count == 2


def test_limit_keeps_the_top_share():
    up = np.linspace(0.3, 0.7, 101)
    probabilities = np.column_stack([np.full(101, 0.3), 0.7 - up, up])
    limit = confidence_limit(probabilities, 0.05)
    assert np.count_nonzero(np.abs(up - 0.3) >= limit - 1e-12) == 6


def test_blocks_give_a_wider_interval_than_decisions():
    times = np.arange(36_000) * SECOND
    blocks = number_blocks(times, 900)
    assert len(np.unique(blocks)) == 40
    # The same value during a whole block: 40 proofs, not 36,000.
    values = np.random.default_rng(1).normal(size=40)[blocks]
    ones = np.ones(len(values))
    value, low, high = ratio_interval(values, ones, blocks, 2000, 1)
    simple = ratio_interval(values, ones, np.arange(len(values)), 200, 1)
    assert value == pytest.approx(np.mean(values))
    assert high - low > 10 * (simple[2] - simple[1])


def test_scaler_uses_only_its_own_rows_and_hides_constant_features():
    training = np.array([[1.0, 60.0], [3.0, 60.0], [np.nan, 60.0]])
    scaler = Scaler(training)
    result = scaler.transform(np.array([[2.0, 5.0], [np.nan, 60.0], [1000.0, 60.0]]))
    assert result.tolist() == [[0.0, 0.0], [0.0, 0.0], [5.0, 0.0]]


def test_mirror_rows():
    matrix = random_matrix(3)
    rows, classes = add_mirror_rows(NAMES, matrix, np.array([UP, NEITHER, DOWN]))
    assert classes.tolist() == [UP, NEITHER, DOWN, DOWN, NEITHER, UP]
    np.testing.assert_array_equal(rows[3:, 3], -matrix[:, 3])
    np.testing.assert_array_equal(rows[3:, :3], matrix[:, :3])


def test_logistic_finds_a_known_signal_and_is_symmetric():
    matrix = random_matrix(20_000)
    generator = np.random.default_rng(2)
    is_up = generator.random(20_000) < 1 / (1 + np.exp(-matrix[:, 3]))
    classes = np.where(is_up, UP, DOWN)
    classes[generator.random(20_000) < 0.25] = NEITHER
    model = fit_logistic_models(NAMES, matrix, classes, [0.0001])[0.0001]
    test_matrix = random_matrix(1000, seed=3)
    probabilities = model.predict(test_matrix)
    up_share = probabilities[:, UP] / (probabilities[:, UP] + probabilities[:, DOWN])
    np.testing.assert_allclose(up_share, 1 / (1 + np.exp(-test_matrix[:, 3])), atol=0.05)
    # Up and down exchanged in the features = up and down exchanged in the probabilities.
    flipped = test_matrix.copy()
    flipped[:, 3] = -flipped[:, 3]
    np.testing.assert_allclose(model.predict(flipped)[:, UP], probabilities[:, DOWN], atol=1e-3)


def test_smallest_leaf():
    # The example of the journal: 50 windows of 1 minute, one decision per second.
    assert smallest_leaf_rows(50, 60, 1) == 6000
    assert smallest_leaf_rows(50, 10, 1) == 1000


def test_trees_find_a_link_that_a_line_cannot_see():
    """The flow gives the direction only when the spread is 1 or 2. With 3 or 4, it is the opposite."""
    generator = np.random.default_rng(7)
    matrices = [random_matrix(20_000, seed=8), random_matrix(10_000, seed=9)]
    classes = []
    for matrix in matrices:
        signal = np.where(matrix[:, 1] <= 2, matrix[:, 3], -matrix[:, 3])
        classes.append(np.where(generator.random(len(matrix)) < 1 / (1 + np.exp(-2 * signal)), UP, DOWN))
        classes[-1][generator.random(len(matrix)) < 0.25] = NEITHER
    settings = {
        "leaf_counts": [7], "windows_per_leaf": [5], "learning_rate": 0.1, "most_trees": 200, "patience": 20,
        "feature_share": 1.0, "row_share": 0.5, "seed": 1,
    }
    training = (matrices[0], classes[0])
    trees = fit_boosting_models(NAMES, training, (matrices[1], classes[1]), settings, 10, 1)["7 leaves, 5 windows"]
    line = fit_logistic_models(NAMES, matrices[0], classes[0], [0.001])[0.001]
    assert auc_scores(trees.predict(matrices[1]), classes[1])[1] > 0.75
    assert auc_scores(line.predict(matrices[1]), classes[1])[1] < 0.55
    assert sum(trees.importance().values()) == pytest.approx(1.0)


def test_logistic_finds_nothing_in_noise():
    matrix = random_matrix(20_000)
    classes = np.random.default_rng(4).integers(0, 3, 20_000)
    model = fit_logistic_models(NAMES, matrix, classes, [0.01])[0.01]
    new_classes = np.random.default_rng(5).integers(0, 3, 5000)
    loss = mean_log_loss(model.predict(random_matrix(5000, seed=6)), new_classes)
    assert loss == pytest.approx(np.log(3), abs=0.002)
