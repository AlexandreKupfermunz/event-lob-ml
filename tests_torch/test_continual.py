"""Tests of phase 10 with PyTorch: updates, going on after a stop, measures, and the whole experiment."""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.continual import experiment as experiment_module  # noqa: E402
from src.continual.block_validation import BlockValidationDay  # noqa: E402
from src.continual.day_measure import measure_path, read_measure, read_run  # noqa: E402
from src.continual.experiment import Experiment  # noqa: E402
from src.continual.model_names import choose_settings  # noqa: E402
from src.continual.update_run import FINAL_FILE, UpdatePlan, UpdateRun  # noqa: E402
from src.evaluation.continual_report import build_report, list_missing_measures  # noqa: E402
from src.evaluation.token_loss import FIRST_OF_EVENT  # noqa: E402
from src.training.pretraining_run import MessageSession, Pretraining, load_file  # noqa: E402
from tests_torch.test_pretraining import PROJECT_ROOT, config, write_random_session  # noqa: E402, F401

TINY = {"name": "tiny", "width": 16, "layers": 1, "heads": 2}
WEEK = ["2025-02-03", "2025-02-04", "2025-02-05", "2025-02-06", "2025-02-07"]


@pytest.fixture
def small(config, tmp_path):  # noqa: F811
    """A very small experiment on random tokens: two start models, then the two steps."""
    for seed, day in enumerate(WEEK[3:]):
        write_random_session(tmp_path / "tokens", day, seed + 3)
    folders = {}
    for name, last in [("round1", 2), ("round2", 3)]:
        start_config = dict(config, training=WEEK[:last], validation=WEEK[last], most_passes=1,
                            checkpoint_dir=str(tmp_path / name))
        Pretraining(start_config, "tiny", PROJECT_ROOT, "cpu").run()
        folders[name] = str(tmp_path / name / "tiny")
    settings = {name: config[name] for name in [
        "vocabulary_path", "tokens_dir", "stream", "windows", "context", "chained_heads", "sequences_per_step",
        "precision", "weight_decay", "largest_gradient", "last_learning_rate_share"]}
    settings.update({
        "checkpoint_dir": str(tmp_path / "phase10"), "measures_dir": str(tmp_path / "measures"),
        "steps_between_saves": 3, "block_minutes": 15, "draw_count": 100, "draw_seed": 1,
        "update": {"learning_rates": [0.001, 0.003], "passes": [1, 2], "warm_up_steps": 2, "equal_bits": 0.005},
        "retraining": {"size": TINY, "learning_rate": 0.01, "passes": 2, "warm_up_steps": 3, "seed": 1},
        "steps": [
            {"name": "step1", "old_days": WEEK[:2], "update_day": WEEK[2], "measure_day": WEEK[3], "seeds": [1],
             "start": {"name": "round1", "folder": folders["round1"]},
             "retrained": {"name": "round2", "folder": folders["round2"]}},
            {"name": "step2", "old_days": WEEK[:3], "update_day": WEEK[3], "measure_day": WEEK[4], "seeds": [1, 2],
             "start": {"name": "round2", "folder": folders["round2"]}}],
        "known_losses": [{"model": "round1", "day": WEEK[2], "bits": 1.0}],
    })
    return settings


def build_plan(small_config, method="replay", passes=2):
    """An update of the first start model."""
    return UpdatePlan("try", method, WEEK[:3], 0.003, passes, 2, 1, TINY,
                      small_config["steps"][0]["start"]["folder"] + "/best.pt")


def open_sessions(small_config, days):
    """Tokens of some days."""
    return [MessageSession(small_config, day, PROJECT_ROOT) for day in days]


def test_the_retraining_is_the_pretraining_of_phase_8(small, config):  # noqa: F811
    """Same days, settings and seed: exactly the same weights as the code of phase 8 after its last pass."""
    old = Pretraining(dict(config, training=WEEK[:3], validation=WEEK[3], patience_passes=99), "tiny",
                      PROJECT_ROOT, "cpu")
    old.run()
    plan = UpdatePlan("again", "retrained", WEEK[:3], 0.01, 2, 3, 1, TINY, None)
    new = UpdateRun(small, plan, open_sessions(small, WEEK[:3]), PROJECT_ROOT, "cpu")
    new.run()
    assert new.step == old.step
    for name, weights in old.model.state_dict().items():
        assert torch.equal(weights, new.model.state_dict()[name])


def test_an_update_starts_from_the_old_weights(small):
    """Before the first step: the start model. After: other weights. The start file does not change."""
    plan = build_plan(small)
    start = load_file(PROJECT_ROOT / plan.start_path)["model"]
    run = UpdateRun(small, plan, open_sessions(small, plan.days), PROJECT_ROOT, "cpu")
    for name, weights in start.items():
        assert torch.equal(weights, run.model.state_dict()[name])
    run.run()
    assert any(not torch.equal(weights, run.model.state_dict()[name]) for name, weights in start.items())
    again = load_file(PROJECT_ROOT / plan.start_path)["model"]
    assert all(torch.equal(weights, again[name]) for name, weights in start.items())


def test_a_stopped_update_gives_the_same_model(small, monkeypatch):
    """Stopped in the middle of the second pass, then started again: exactly the same weights and history."""
    plan = build_plan(small)
    complete = UpdateRun(small, plan, open_sessions(small, plan.days), PROJECT_ROOT, "cpu")
    complete.run()
    other = dict(small, checkpoint_dir=small["checkpoint_dir"] + "_2")
    normal_step = UpdateRun._train_step
    stop_step = complete.step * 3 // 4

    def step_with_a_stop(self, blocks, steps_of_pass):
        if self.step == stop_step:
            raise KeyboardInterrupt
        return normal_step(self, blocks, steps_of_pass)

    monkeypatch.setattr(UpdateRun, "_train_step", step_with_a_stop)
    stopped = UpdateRun(other, plan, open_sessions(small, plan.days), PROJECT_ROOT, "cpu")
    with pytest.raises(KeyboardInterrupt):
        stopped.run()
    assert not (stopped.folder / FINAL_FILE).exists()
    monkeypatch.setattr(UpdateRun, "_train_step", normal_step)
    second = UpdateRun(other, plan, open_sessions(small, plan.days), PROJECT_ROOT, "cpu")
    assert second.restore()
    assert 0 < second.step <= stop_step
    second.run()
    assert second.step == complete.step
    assert second.history == complete.history
    for name, weights in complete.model.state_dict().items():
        assert torch.equal(weights, second.model.state_dict()[name])


def test_other_settings_are_refused(small):
    """Never go on with a save made with other settings."""
    plan = build_plan(small, passes=1)
    UpdateRun(small, plan, open_sessions(small, plan.days), PROJECT_ROOT, "cpu").run()
    other_plan = build_plan(small, method="naive", passes=1)
    with pytest.raises(ValueError):
        UpdateRun(small, other_plan, open_sessions(small, plan.days), PROJECT_ROOT, "cpu").restore()


def test_the_blocks_of_time_give_the_loss_of_the_day(small):
    """Same sums and same counts as the table of phase 8. A second measure does not add to the first."""
    plan = build_plan(small)
    session = open_sessions(small, [WEEK[3]])[0]
    model = UpdateRun(small, plan, open_sessions(small, plan.days), PROJECT_ROOT, "cpu").model
    day = BlockValidationDay(small, session, WEEK[3])
    first = day.measure_day(model, "cpu", "float32")
    measure = day.measure_day(model, "cpu", "float32")
    assert np.array_equal(first.block_sums, measure.block_sums)
    assert len(measure.block_numbers) > 3
    assert measure.block_counts.sum() == len(session.rows) - 1
    assert measure.block_sums.sum() / measure.block_counts.sum() == pytest.approx(measure.table.total())
    assert (measure.block_sums[:, 1].sum() / measure.block_counts[:, 1].sum()
            == pytest.approx(measure.table.total(messages=FIRST_OF_EVENT)))


def test_the_whole_experiment(small, monkeypatch):
    """Every measure is there, the last day is read only after the choice, and nothing is done twice."""
    opened = []
    normal_open = Experiment._open_session
    normal_choice = experiment_module.choose_settings

    def open_and_note(self, day):
        opened.append(day)
        return normal_open(self, day)

    def choose_and_note(*arguments):
        opened.append("choice")
        return normal_choice(*arguments)

    monkeypatch.setattr(Experiment, "_open_session", open_and_note)
    monkeypatch.setattr(experiment_module, "choose_settings", choose_and_note)
    Experiment(small, PROJECT_ROOT, "cpu").run()
    assert opened.index("choice") < opened.index(WEEK[4])
    folder = small["measures_dir"]
    assert list_missing_measures(small, folder) == []
    report = build_report(small, folder)
    assert "nan" not in report

    chosen = choose_settings(small, lambda name, day: read_measure(folder, name, day)[0].table.total())
    setting = chosen["naive"]
    names = ["step2_{}_rate{}_passes{}_seed1".format(method, setting.learning_rate, setting.passes)
             for method in ["naive", "control"]]
    assert read_run(folder, names[0])["steps"] == read_run(folder, names[1])["steps"]

    def no_training(self):
        raise AssertionError("A training was done again")

    monkeypatch.setattr(UpdateRun, "run", no_training)
    Experiment(small, PROJECT_ROOT, "cpu").run()
    assert build_report(small, folder) == report
    measure_path(folder, "step2_retrained", WEEK[4]).unlink()
    assert list_missing_measures(small, folder) == [("step2_retrained", WEEK[4])]
    changed = copy.deepcopy(small)
    changed["retraining"]["learning_rate"] = 0.02
    with pytest.raises(ValueError):
        Experiment(changed, PROJECT_ROOT, "cpu").run()
