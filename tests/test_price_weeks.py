"""Tests of phase 9 on several weeks, without PyTorch: roles, new features, blocks of the past, report."""

import copy
import pathlib

import numpy as np
import pytest
import yaml

from src.evaluation import price_report
from src.evaluation.price_report import HorizonResults, Outcomes, build_report, list_model_names
from src.features.feature_sets import (LEVEL_NAMES, WITH_LEVELS, WITH_PAST, is_signed, list_features, mirror_matrix)
from src.features.price_features import compute_levels, compute_past_moves, count_past_messages
from src.training.past_blocks import PastLayout, build_layout, describe_blocks, read_past
from src.training.price_days import check_roles, is_compared, list_sessions, prediction_path, write_predictions

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((PROJECT_ROOT / "configs/price/weeks_nq.yaml").read_text(encoding="utf-8"))
SECOND = 1_000_000_000


def test_roles_of_the_weeks():
    """40 + 5 + 10 sessions, in order. The final test is not in the config."""
    check_roles(CONFIG)
    assert [len(list_sessions(CONFIG, role)) for role in ["training", "choice", "test"]] == [40, 5, 10]
    wrong = dict(CONFIG, choice_weeks=["2025-02-02"])
    with pytest.raises(ValueError):
        check_roles(wrong)


def test_compared_decisions():
    """One every 5 seconds, from 09:30 to 16:00 New York: 13:30 UTC in summer."""
    start = np.datetime64("2026-06-10T13:29:00", "ns").astype(np.int64)
    times = start + np.arange(7 * 3600) * SECOND
    kept = times[is_compared(CONFIG, "2026-06-10", times)]
    assert len(kept) == 6.5 * 3600 / 5
    assert kept[0] == start + 60 * SECOND


def test_levels_and_their_mirror():
    """Exchanging the two sides of the book changes the sign of the differences, and nothing else."""
    book = np.random.default_rng(1).integers(0, 256, (50, 60), dtype=np.uint8)
    order = np.concatenate([np.r_[first + 10:first + 20, first:first + 10] for first in [0, 20, 40]])
    names = ["own_" + name for name in LEVEL_NAMES]
    matrix = np.column_stack(list(compute_levels(book).values()))
    mirrored = np.column_stack(list(compute_levels(book[:, order]).values()))
    np.testing.assert_allclose(mirror_matrix(names, matrix), mirrored, atol=1e-6)
    assert list(compute_levels(book)) == LEVEL_NAMES
    assert compute_levels(book)["level_count_gap_3"][0] == pytest.approx(
        np.log1p(float(book[0, 23])) - np.log1p(float(book[0, 33])), abs=1e-5)


def test_new_versions_add_to_version_3():
    """So the difference with version 3 answers one question."""
    base = list_features(3)
    assert list_features(WITH_PAST)[:len(base)] == base
    assert list_features(WITH_LEVELS)[:len(base)] == base
    assert len(list_features(WITH_PAST)) == len(base) + 6
    assert is_signed("own_move_10") and not is_signed("own_past_range") and not is_signed("own_past_messages")


def test_last_10_seconds():
    """Only the past, and no value when the session is too young."""
    mid = np.cumsum(np.random.default_rng(2).integers(-3, 4, 100)).astype(float)
    moves = compute_past_moves(mid)
    assert np.isnan(moves["past_range_ticks"][:10]).all()
    for row in [10, 57]:
        window = mid[row - 10:row + 1]
        assert moves["past_range_ticks"][row] == window.max() - window.min()
        assert moves["past_volatility_ticks"][row] == pytest.approx(np.sqrt((np.diff(window) ** 2).sum()))
    messages = np.array([0, 1, 5, 10, 10, 11]) * SECOND
    np.testing.assert_allclose(count_past_messages(messages, np.array([10, 11]) * SECOND), np.log1p([4, 4]))


def test_layout_of_the_past():
    """Large blocks first (the oldest), small blocks next to the recent messages."""
    layout = build_layout(CONFIG["finetuning"]["models"][1]["past"])
    assert layout.message_count == 40_320
    assert len(layout.block_sizes) == 240
    assert layout.block_sizes[0] == 512 and layout.block_sizes[-1] == 16
    assert layout.starts[1] == 512 and layout.starts[-1] == 40_320 - 16


class SmallSession:
    """One message out of two belongs to the stream. Field 0 = place of the message + 1."""

    def __init__(self, count):
        self.tokens = np.zeros((2 * count, 3), dtype=np.uint8)
        self.tokens[::2, 0] = np.arange(count) + 1
        self.times = np.arange(2 * count) * SECOND + 1
        self.rows = self

    def read(self, start, count):
        """Rows of the stream."""
        assert start >= 0
        return 2 * np.arange(start, start + count)


def test_the_past_stops_before_the_recent_messages():
    """Context 5, last message 40: the recent messages are 36 to 40, so the blocks end at message 35."""
    session = SmallSession(100)
    layout = PastLayout((8, 8, 2, 2))
    tokens, times = read_past(session, 40, 5, layout)
    assert (tokens[:, 0] - 1).tolist() == list(range(16, 36))
    assert times[-1] == session.times[70]
    numbers = describe_blocks(times, session.times[80], layout)
    np.testing.assert_allclose(numbers[-1], [np.log(10.001), np.log(2.001), 0], rtol=1e-5)
    np.testing.assert_allclose(numbers[0], [np.log((40 - 23) * 2 + 0.001), np.log(14.001), 0], rtol=1e-5)


def test_the_start_of_a_session_has_empty_blocks():
    """12 old messages for 20 places: the first block is empty, the second one is half empty."""
    layout = PastLayout((8, 8, 2, 2))
    session = SmallSession(100)
    tokens, times = read_past(session, 16, 5, layout)
    assert tokens[:8, 0].tolist() == [0] * 8
    assert (tokens[8:, 0] - 1).tolist() == list(range(12))
    numbers = describe_blocks(times, session.times[32], layout)
    assert numbers[:, 2].tolist() == [1, 0, 0, 0]
    assert numbers[0, :2].tolist() == [0, 0]
    nothing = read_past(session, 4, 5, layout)
    assert nothing[0].sum() == 0
    assert describe_blocks(nothing[1], session.times[8], layout)[:, 2].tolist() == [1, 1, 1, 1]


def make_outcomes(config, role, seed):
    """Random labels every 5 seconds of the compared window."""
    generator = np.random.default_rng(seed)
    times = []
    sessions = []
    for name in list_sessions(config, role):
        start = np.datetime64(name + "T15:00:00", "ns").astype(np.int64)
        times.append(start + np.arange(1200) * 5 * SECOND)
        sessions.append(np.full(1200, name))
    times = np.concatenate(times)
    classes = generator.integers(0, 3, len(times))
    outcomes = {"exit_ts_ns": times + 7 * SECOND, "exit_move_ticks": (classes - 1) * 10.0,
                "exit_spread_ticks": np.full(len(times), 2.0)}
    return Outcomes(times, np.concatenate(sessions), classes, np.full(len(times), 2.0), outcomes)


@pytest.fixture
def results(tmp_path, monkeypatch):
    """Every model gives 1/3 to each class, except `summaries`, which knows a part of the answer."""
    config = copy.deepcopy(CONFIG)
    config.update({"predictions_dir": str(tmp_path), "draw_count": 200})
    outcomes = {"choice": make_outcomes(config, "choice", 1), "test": make_outcomes(config, "test", 2)}
    monkeypatch.setattr(price_report, "load_outcomes", lambda config, role, horizon, root: outcomes[role])
    monkeypatch.setattr(price_report, "load_training_classes", lambda config, horizon, root: np.arange(3))
    generator = np.random.default_rng(3)
    for name in list_model_names(config):
        parts = []
        for role in ["choice", "test"]:
            probabilities = np.full((len(outcomes[role].times), 3), 1 / 3)
            probabilities += generator.normal(0, 1e-4, probabilities.shape)
            if name == "summaries":
                probabilities[np.arange(len(probabilities)), outcomes[role].classes] += 0.1
            parts.append((outcomes[role].times, probabilities / probabilities.sum(axis=1, keepdims=True)))
        write_predictions(prediction_path(config, name, 10, PROJECT_ROOT), parts[0], parts[1], "setting")
    return config, outcomes, HorizonResults(config, 10, PROJECT_ROOT)


def test_rule_and_report(results):
    """Only the model that knows something reaches the rule."""
    config, _, horizon_results = results
    best = horizon_results.find_best_reference()
    assert horizon_results.is_success("summaries", best)
    assert not horizon_results.is_success("messages", best)
    assert not horizon_results.is_success("messages", "summaries")
    report = build_report(config, [horizon_results])
    assert "Not finished" not in report
    assert "nan" not in report
    assert len(horizon_results.weeks) == 12_000
    assert set(horizon_results.weeks) == set(config["test_weeks"])


def test_one_bad_week_is_not_a_success(results):
    """A large mean gain is not enough: each week must be above 0."""
    config, _, horizon_results = results
    gains = horizon_results.losses["summaries"]
    bad = horizon_results.weeks == config["test_weeks"][1]
    gains[0, bad] = horizon_results.losses["naive"][:, bad].sum(axis=0) + 0.01
    gains[0, ~bad] -= 0.5
    best = horizon_results.find_best_reference()
    assert horizon_results.skill("summaries", best)[1] > 0
    assert not horizon_results.is_success("summaries", best)


def test_other_decisions_are_refused(results):
    """A model must have exactly the same decisions."""
    config, outcomes, _ = results
    times = outcomes["test"].times
    probabilities = np.full((len(times), 3), 1 / 3)
    choice = (outcomes["choice"].times, np.full((len(outcomes["choice"].times), 3), 1 / 3))
    write_predictions(prediction_path(config, "messages", 10, PROJECT_ROOT), choice, (times + 1, probabilities), "")
    with pytest.raises(ValueError):
        HorizonResults(config, 10, PROJECT_ROOT)
