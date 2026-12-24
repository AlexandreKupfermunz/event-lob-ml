"""Tests of phase 9 without PyTorch: mirrored tokens, vector files, rows of the regression, success rule."""

import pathlib

import numpy as np
import pytest

from src.evaluation.probing_report import reaches_rule
from src.evaluation.seed_report import compare_with_seeds
from src.features.feature_sets import list_features
from src.models.decision_inputs import UP
from src.models.logistic import fit_logistic_models, fit_on_rows, add_mirror_rows
from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES
from src.tokenizer.mirror import check_equal_sides, mirror_tokens
from src.tokenizer.vocabulary import load_vocabulary
from src.training.probing_run import build_rows, find_vector_folder, move_labels
from src.training.vector_file import (
    MIRROR, NORMAL, build_vector_paths, is_complete, read_vectors, write_vectors,
)
from src.training.decision_rows import DecisionRows

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
VOCABULARY = load_vocabulary(PROJECT_ROOT / "configs" / "tokenizer" / "vocabulary_v1.json")
DAY = "2025-02-03"


def encode_message(side, bid_size, ask_size, imbalance, mid_move, market):
    """Tokens of one message, from its raw values. The other fields are 5."""
    tokens = np.full((1, len(FIELD_NAMES)), 5, dtype=np.uint8)
    values = {"best_bid_size": bid_size, "best_ask_size": ask_size, "imbalance": imbalance, "mid_move": mid_move}
    for field, value in values.items():
        tokens[0, FIELD_COLUMNS[field]] = VOCABULARY.encode(field, np.array([value]), np.array([market]))[0]
    tokens[0, FIELD_COLUMNS["side"]] = VOCABULARY.category_id("side", side)
    return tokens


@pytest.mark.parametrize("market", [0, 1])
def test_mirrored_tokens_are_the_tokens_of_the_flipped_market(market):
    """Exchange first and encode after = encode first and exchange after."""
    generator = np.random.default_rng(3)
    for _ in range(300):
        bid_size, ask_size = generator.integers(1, 250, 2)
        imbalance = generator.integers(-1000, 1001)
        mid_move = generator.integers(-8, 9)
        normal = encode_message("A", bid_size, ask_size, imbalance, mid_move, market)
        flipped = encode_message("B", ask_size, bid_size, -imbalance, -mid_move, market)
        assert np.array_equal(mirror_tokens(normal, VOCABULARY), flipped)


def test_mirror_twice_gives_the_same_tokens():
    """Also for the empty values, which never change."""
    generator = np.random.default_rng(4)
    tokens = np.stack([generator.integers(0, VOCABULARY.id_count(name), 500) for name in FIELD_NAMES], axis=1)
    tokens = tokens.astype(np.uint8)
    mirrored = mirror_tokens(tokens, VOCABULARY)
    assert np.array_equal(mirror_tokens(mirrored, VOCABULARY), tokens)
    for field in ["side", "imbalance", "mid_move"]:
        is_empty = tokens[:, FIELD_COLUMNS[field]] < 2
        assert np.array_equal(mirrored[is_empty, FIELD_COLUMNS[field]], tokens[is_empty, FIELD_COLUMNS[field]])


def test_groups_with_different_sides_are_refused():
    """[-1, 0] is symmetric: -1 and less, 0, 1 and more. [-2, 0] is not."""
    check_equal_sides([-1, 0], "mid_move")
    with pytest.raises(ValueError):
        check_equal_sides([-2, 0], "mid_move")


def write_small_vectors(folder, kind, first_value):
    """3 decisions, 2 numbers per vector."""
    vectors = np.arange(6, dtype=np.float32).reshape(3, 2) + first_value
    paths = build_vector_paths(folder, "nq_round1", DAY, kind)
    write_vectors(paths, vectors, np.array([10, 20, 30]), {"seed": 1})
    return paths


def test_vector_files(tmp_path):
    """The rows follow the times. A missing decision and other settings are refused."""
    paths = write_small_vectors(tmp_path, NORMAL, 0)
    assert read_vectors(tmp_path, "nq_round1", DAY, NORMAL, np.array([20, 30])).tolist() == [[2, 3], [4, 5]]
    for wrong_time in [15, 40]:
        with pytest.raises(ValueError):
            read_vectors(tmp_path, "nq_round1", DAY, NORMAL, np.array([20, wrong_time]))
    assert is_complete(paths, {"seed": 1})
    with pytest.raises(ValueError):
        is_complete(paths, {"seed": 2})
    assert not is_complete(build_vector_paths(tmp_path, "nq_round1", DAY, MIRROR), {"seed": 1})


def test_rows_of_the_regression(tmp_path):
    """Base features + vector. The mirror uses the other sign and the other vector file."""
    write_small_vectors(tmp_path / "vectors", NORMAL, 0)
    write_small_vectors(tmp_path / "vectors", MIRROR, 100)
    features = {name: np.full(3, 1.0) for name in list_features(3)}
    rows = DecisionRows(np.array([10, 20, 30]), features, {})
    config = {"vectors_dir": "vectors"}
    round_config = {"trained_vectors": "nq_round1"}
    model_config = {"name": "P2", "version": 3, "vectors": "trained"}
    names, normal = build_rows(config, round_config, model_config, DAY, rows, NORMAL, tmp_path)
    _, mirrored = build_rows(config, round_config, model_config, DAY, rows, MIRROR, tmp_path)
    assert names[-2:] == ["state_0", "state_1"]
    assert normal[:, -2:].tolist() == [[0, 1], [2, 3], [4, 5]]
    assert mirrored[:, -2:].tolist() == [[100, 101], [102, 103], [104, 105]]
    assert normal[0, names.index("own_fast_ofi")] == 1
    assert mirrored[0, names.index("own_fast_ofi")] == -1
    assert mirrored[0, names.index("spread_ticks")] == 1


def test_fit_on_rows_is_the_phase_6_model():
    """The mirror rows made before or inside give the same probabilities."""
    generator = np.random.default_rng(1)
    names = ["own_fast_ofi", "spread_ticks"]
    matrix = np.column_stack([generator.normal(size=400), generator.integers(1, 5, 400)]).astype(np.float32)
    classes = np.where(matrix[:, 0] + generator.normal(size=400) > 0, UP, 0)
    classes[:80] = 1
    first = fit_logistic_models(names, matrix, classes, [0.01])[0.01]
    rows, row_classes = add_mirror_rows(names, matrix, classes)
    second = fit_on_rows(names, rows, row_classes, [0.01])[0.01]
    np.testing.assert_allclose(first.predict(matrix), second.predict(matrix))


def test_moved_labels():
    """Each decision takes a later label. Every label is used once."""
    assert move_labels(np.array([0, 1, 2, 3]), 1).tolist() == [1, 2, 3, 0]


def test_success_rule():
    """Large enough, interval above 0, and positive in the two rounds."""
    assert reaches_rule((0.012, 0.002, 0.02), [0.01, 0.014], 0.01)
    assert not reaches_rule((0.008, 0.002, 0.014), [0.01, 0.006], 0.01)
    assert not reaches_rule((0.012, -0.001, 0.02), [0.01, 0.014], 0.01)
    assert not reaches_rule((0.012, 0.002, 0.02), [0.03, -0.006], 0.01)


def test_folder_of_the_vectors():
    """"trained" depends on the round. Another word is the folder itself."""
    round_config = {"trained_vectors": "nq_round2"}
    assert find_vector_folder(round_config, "trained") == "nq_round2"
    assert find_vector_folder(round_config, "nq_round1_seed2") == "nq_round1_seed2"


def test_rule_of_the_seeds():
    """At least 1 point above the mean, and above the best seed."""
    luck, gain, is_reached = compare_with_seeds([0.034, 0.031, 0.036], 0.037, 0.01)
    assert luck == pytest.approx(0.005)
    assert gain == pytest.approx(0.0033, abs=1e-4)
    assert not is_reached
    assert compare_with_seeds([0.034, 0.031, 0.036], 0.05, 0.01)[2]
    assert not compare_with_seeds([0.01, 0.01, 0.06], 0.05, 0.01)[2]
