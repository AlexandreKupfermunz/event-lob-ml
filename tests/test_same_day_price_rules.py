"""Tests of the same-day test on the price, without PyTorch: order, known answers, recalibration, choice."""

import pathlib

import numpy as np
import pytest
import yaml

from src.continual.price_plan import (CONTINUOUS, LATE, choose_message_rate, list_days, list_known_decisions,
                                      list_window_slots, plan_frozen_week, plan_learning_week, predictions_path)
from src.continual.same_day_plan import Learn, slot_bounds
from src.evaluation import same_day_price_report
from src.evaluation.price_report import Outcomes
from src.evaluation.recalibration import apply_correction, fit_correction, recalibrate_week, size_scores
from src.evaluation.same_day_price_report import build_report, list_missing_runs
from src.training.price_days import list_sessions, prediction_path, write_predictions

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((PROJECT_ROOT / "configs/continual/same_day_price.yaml").read_text(encoding="utf-8"))
PRICE_CONFIG = yaml.safe_load((PROJECT_ROOT / CONFIG["price_config"]).read_text(encoding="utf-8"))
WINDOW = PRICE_CONFIG["window"]
SECOND = 1_000_000_000


def test_weeks_do_not_mix():
    """The settings week is the choice week of phase 9, and the test weeks are the same."""
    assert [CONFIG["settings_week"]] == PRICE_CONFIG["choice_weeks"]
    assert CONFIG["test_weeks"] == PRICE_CONFIG["test_weeks"]
    assert CONFIG["heads"]["week"] in PRICE_CONFIG["training_weeks"]


def test_continuous_and_late_differ_by_24_hours():
    """Before each measure: everything until this slot, today for `continuous`, the day before for `late`."""
    days = list_days("2026-06-07")
    plan = plan_learning_week(CONFIG, WINDOW, 0.0001, "2026-06-07")
    learned = []
    counts = {CONTINUOUS: 0, LATE: 0}
    for action in plan.actions:
        if isinstance(action, Learn):
            learned.append((action.day, action.slot))
            continue
        day_number = days.index(action.day)
        if action.version == LATE:
            day_number = day_number - 1
        expected = [(day, slot) for day in days[:day_number] for slot in range(46)]
        expected += [(days[day_number], slot) for slot in range(action.slot)]
        assert learned == expected
        counts[action.version] += 1
    assert counts == {CONTINUOUS: 4 * 13, LATE: 4 * 13}
    assert len(plan_frozen_week(CONFIG, WINDOW, "2026-06-07").actions) == 5 * 13


def test_only_known_answers_are_learned():
    """No answer after the end of the slot, and each decision is learned once."""
    times = np.arange(0, 7200) * SECOND + 1_780_000_200 * SECOND
    slot = 1800 * SECOND
    first = times[0] // slot * slot + slot
    seen = []
    for number in range(3):
        chosen = list_known_decisions(times, first + number * slot, first + (number + 1) * slot, 60, 10)
        assert (times[chosen] + 60 * SECOND <= first + (number + 1) * slot).all()
        assert (times[chosen] // SECOND % 10 == 0).all()
        assert len(chosen) == 180
        seen += chosen.tolist()
    assert len(seen) == len(set(seen))
    assert np.array_equal(np.diff(seen), np.full(len(seen) - 1, 10))


def random_probabilities(count, seed):
    """Probabilities with a different size for each decision."""
    generator = np.random.default_rng(seed)
    neither = generator.uniform(0.1, 0.5, count)
    up = (1 - neither) * generator.uniform(0.4, 0.6, count)
    return np.stack([1 - neither - up, neither, up], axis=1)


def draw_classes(probabilities, seed):
    """What happens, with these probabilities."""
    draws = np.random.default_rng(seed).uniform(size=len(probabilities))
    return (draws[:, np.newaxis] > np.cumsum(probabilities, axis=1)).sum(axis=1)


def test_correction_finds_a_known_mistake():
    """The truth has slope 0.8 and shift 0.5. Up against down does not change."""
    probabilities = random_probabilities(60_000, 1)
    truth = apply_correction(probabilities, [0.8, 0.5])
    np.testing.assert_allclose(truth.sum(axis=1), 1)
    np.testing.assert_allclose(truth[:, 2] / truth[:, 0], probabilities[:, 2] / probabilities[:, 0])
    classes = draw_classes(truth, 2)
    np.testing.assert_allclose(fit_correction(size_scores(probabilities), classes != 1), [0.8, 0.5], atol=0.06)


def test_recalibration_does_not_read_the_future():
    """Other answers in the last slot, or not known at its start, change nothing."""
    start = 1_780_000_200 * SECOND
    times = start + np.arange(0, 3 * 1800, 5) * SECOND
    probabilities = random_probabilities(len(times), 3)
    classes = draw_classes(probabilities, 4)
    first = recalibrate_week(times, probabilities, classes, 60, 1800)
    changed = classes.copy()
    last_start = times[-1] // (1800 * SECOND) * 1800 * SECOND
    hidden = times + 60 * SECOND > last_start
    changed[hidden] = 1
    assert np.array_equal(first, recalibrate_week(times, probabilities, changed, 60, 1800))
    first_slot = times // (1800 * SECOND) == times[0] // (1800 * SECOND)
    assert np.array_equal(first[first_slot], probabilities[first_slot])
    assert not np.array_equal(first[~first_slot], probabilities[~first_slot])


def compared_times(day):
    """One decision every 5 seconds in the measured slots."""
    return np.arange(slot_bounds(day, 31, 30)[0], slot_bounds(day, 43, 30)[1], 5 * SECOND)


def write_run(config, plan, truth, root):
    """Predictions of a run: `continuous` knows more than the other versions."""
    versions, times, classes, probabilities = [], [], [], []
    for action in plan.actions:
        if isinstance(action, Learn):
            continue
        bounds = slot_bounds(action.day, action.slot, 30)
        slot_times = compared_times(action.day)
        slot_times = slot_times[(slot_times >= bounds[0]) & (slot_times < bounds[1])]
        answers = truth[action.day][np.searchsorted(compared_times(action.day), slot_times)]
        found = np.full((len(slot_times), 2, 3), 1 / 3)
        if action.version == CONTINUOUS:
            found[np.arange(len(answers)), :, answers] += 0.1 + (plan.message_rate or 0)
        versions.append(np.full(len(slot_times), action.version))
        times.append(slot_times)
        classes.append(np.stack([answers, answers], axis=1))
        probabilities.append(found / found.sum(axis=2, keepdims=True))
    path = predictions_path(config, plan.name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, versions=np.concatenate(versions), times=np.concatenate(times), classes=np.concatenate(classes),
             probabilities=np.concatenate(probabilities), seconds=1.0)


@pytest.fixture
def finished(tmp_path, monkeypatch):
    """A finished test with random answers."""
    config = dict(CONFIG, predictions_dir="found")
    price_config = dict(PRICE_CONFIG, predictions_dir="phase9", draw_count=200)
    generator = np.random.default_rng(5)
    names = list_sessions(price_config, "choice") + list_sessions(price_config, "test")
    truth = {day: generator.integers(0, 3, len(compared_times(day))) for day in names}

    def make_outcomes(price_config, role, horizon, root):
        days = list_sessions(price_config, role)
        times = np.concatenate([compared_times(day) for day in days])
        classes = np.concatenate([truth[day] for day in days])
        sessions = np.concatenate([np.full(len(truth[day]), day) for day in days])
        spreads = np.full(len(times), 2.0)
        return Outcomes(times, sessions, classes, spreads, {
            "exit_ts_ns": times + SECOND, "exit_move_ticks": (classes - 1) * 9.0, "exit_spread_ticks": spreads})

    monkeypatch.setattr(same_day_price_report, "load_outcomes", make_outcomes)
    monkeypatch.setattr(same_day_price_report, "load_training_classes", lambda config, horizon, root: np.arange(3))
    for week in [config["settings_week"]] + config["test_weeks"]:
        write_run(config, plan_frozen_week(config, WINDOW, week), truth, tmp_path)
        for rate in config["message_learning_rates"]:
            write_run(config, plan_learning_week(config, WINDOW, rate, week), truth, tmp_path)
    for horizon in price_config["horizons"]:
        parts = [(np.concatenate([compared_times(day) for day in list_sessions(price_config, role)]),) for role in
                 ["choice", "test"]]
        parts = [(times, np.full((len(times), 3), 1 / 3)) for times, in parts]
        write_predictions(prediction_path(price_config, "logistic_v5", horizon, tmp_path), parts[0], parts[1], "")
    return config, price_config, tmp_path


def test_choice_and_report(finished):
    """The rate with the lowest loss is kept, and the three questions have an answer."""
    config, price_config, root = finished
    rate, losses = choose_message_rate(config, WINDOW, root)
    assert rate == max(config["message_learning_rates"]) and len(losses) == 3
    report = build_report(config, price_config, root)
    assert report.count("**yes**") == 6                  # three questions, two horizons
    assert "nan" not in report
    assert "104 blocks" not in report and "208 blocks" in report
    predictions_path(config, plan_frozen_week(config, WINDOW, "2026-06-07").name, root).unlink()
    assert list_missing_runs(config, price_config, root) == ["frozen_2026-06-07"]
