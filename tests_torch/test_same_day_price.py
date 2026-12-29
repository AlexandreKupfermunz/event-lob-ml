"""Tests of the same-day test on the price with PyTorch: heads, learning, a stop in the middle, the whole order."""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.continual import price_experiment, price_learning  # noqa: E402
from src.continual.price_experiment import PriceExperiment  # noqa: E402
from src.continual.price_learning import PriceLearner  # noqa: E402
from src.continual.price_plan import (CONTINUOUS, FROZEN, WeekPlan, list_days, plan_frozen_week,  # noqa: E402
                                      plan_learning_week, predictions_path, read_version)
from src.continual.same_day_plan import Learn, Measure, slot_bounds  # noqa: E402
from src.training import price_finetuning  # noqa: E402
from src.training.decision_day import DecisionDay  # noqa: E402
from src.training.price_days import prediction_path, write_predictions  # noqa: E402
from src.training.price_finetuning import PriceFineTuning  # noqa: E402
from src.training.pretraining_run import build_model, load_file, save_file  # noqa: E402
from tests_torch.test_finetuning import PROJECT_ROOT, SETTINGS, VOCABULARY, VOCABULARY_PATH  # noqa: E402
from tests_torch.test_same_day import write_whole_day  # noqa: E402

WEEK = "2026-06-07"
DAYS = list_days(WEEK)
SECOND = 1_000_000_000
WINDOW = ["09:30", "10:30"]
PAST = {"block_sizes": [2, 4], "blocks_per_size": 2, "message_width": 8, "block_width": 8}


class GridDay(DecisionDay):
    """Random answers, one decision every 10 seconds from 18:30 to 17:00."""

    def __init__(self, config, round_config, session_name, root):
        generator = np.random.default_rng(int(session_name[-2:]))
        times = np.arange(slot_bounds(session_name, 1, 30)[0], slot_bounds(session_name, 45, 30)[1], 10 * SECOND)
        self.session_name = session_name
        self.horizons = config["horizons"]
        self.times = {horizon: times for horizon in self.horizons}
        self.classes = {horizon: generator.integers(0, 3, len(times)) for horizon in self.horizons}
        self.features = {horizon: generator.normal(size=(len(times), 6)) for horizon in self.horizons}


@pytest.fixture
def configs(tmp_path, monkeypatch):
    """A fine-tuned model with random weights, on one week of random tokens. The same week has every role."""
    settings = dict(SETTINGS, context=4)
    for seed, day in enumerate(DAYS):
        write_whole_day(tmp_path / "tokens", day, seed)
    for module in [price_finetuning, price_finetuning.finetuning_run, price_learning]:
        monkeypatch.setattr(module, "DecisionDay", GridDay)
    monkeypatch.setattr(price_finetuning, "list_sessions", lambda config, role: DAYS[:1])
    model = build_model(settings, settings["size"], VOCABULARY)
    save_file({"description": settings, "model": model.state_dict()}, tmp_path / "pretrained.pt")
    price_config = {
        "vocabulary_path": str(VOCABULARY_PATH), "tokens_dir": str(tmp_path / "tokens"), "features_dir": "none",
        "labels_dir": "none", "checkpoint_dir": str(tmp_path / "phase9"), "predictions_dir": str(tmp_path / "found9"),
        "horizons": [10, 60], "barrier_multiple": 0.75, "stream": "NQ", "window": WINDOW,
        "seconds_between_compared_decisions": 5,
        "finetuning": {
            "checkpoint": str(tmp_path / "pretrained.pt"), "decisions_per_step": 8, "seconds_between_decisions": 20,
            "seconds_between_choice_decisions": 40, "most_passes": 1, "measures_per_pass": 2, "patience_passes": 1,
            "precision": "float32", "answer_learning_rate": 0.01, "last_learning_rate_share": 0.1,
            "warm_up_steps": 3, "weight_decay": 0.01, "largest_gradient": 1.0, "seed": 1,
            "models": [{"name": "summaries", "start": "pretrained", "transformer_learning_rate": 0.001,
                        "past": PAST}]},
    }
    config = {
        "model": "summaries", "start_horizon": 10, "heads_checkpoint": str(tmp_path / "pretrained.pt"),
        "checkpoint_dir": str(tmp_path / "saves"), "predictions_dir": str(tmp_path / "found"),
        "heads": {"week": WEEK, "steps": 6, "learning_rate": 0.01, "warm_up_steps": 2,
                  "last_learning_rate_share": 0.1},
        "slot_minutes": 30, "seconds_between_learned_decisions": 60, "decisions_per_step": 8,
        "transformer_learning_rate": 0.001, "answer_learning_rate": 0.01, "message_learning_rates": [0.0, 0.01],
        "sequences_per_step": 2, "warm_up_steps": 3, "weight_decay": 0.01, "largest_gradient": 1.0, "seed": 1,
        "seconds_between_saves": 0, "settings_week": WEEK, "test_weeks": [WEEK],
    }
    tuning = PriceFineTuning(price_config, price_config["finetuning"]["models"][0], PROJECT_ROOT, "cpu")
    with torch.no_grad():
        for weights in tuning.model.parameters():
            weights.add_(0.05 * torch.randn(weights.shape, generator=torch.Generator().manual_seed(3)))
    tuning.folder.mkdir(parents=True)
    save_file({"model": tuning.model.state_dict(), "step": 5}, tuning._best_path(10))
    return config, price_config


def make_experiment(configs, **changes):
    """An experiment with its start weights."""
    config = {**copy.deepcopy(configs[0]), **changes}
    experiment = PriceExperiment(config, configs[1], PROJECT_ROOT, "cpu")
    experiment.prepare()
    return experiment


def test_only_the_heads_learn_first(configs):
    """The predictions of the price are the same before and after. The heads are new."""
    experiment = make_experiment(configs)
    finetuned = load_file(experiment.learner.finetuned_path)["model"]
    start = load_file(experiment.start_path)["model"]
    assert all(torch.equal(weights, start[name]) for name, weights in finetuned.items())
    pretrained = load_file(configs[0]["heads_checkpoint"])["model"]
    changed = [name for name in pretrained if name.startswith("heads.")
               and not torch.equal(pretrained[name], start["reader." + name])]
    assert len(changed) > 0
    assert all(weights.requires_grad for weights in experiment.learner.model.parameters())


def test_each_step_changes_its_own_parts(configs):
    """The price does not change the heads. The messages do not change the answers and the summaries."""
    experiment = make_experiment(configs)
    learner = experiment.learner
    path = experiment.start_path
    start = {name: weights.clone() for name, weights in learner.model.state_dict().items()}

    def changed_parts():
        parts = set()
        for name, weights in learner.model.state_dict().items():
            if not torch.equal(weights, start[name]):
                parts.add(name.split(".")[0] + "." + name.split(".")[1])
        return parts

    learner.start(path)
    learner.learn_slot(DAYS[1], 30, 0.0)
    parts = changed_parts()
    assert "reader.layers" in parts and "answers.0" in parts and "summarizer.tables" in parts
    assert "reader.heads" not in parts and "reader.known_tables" not in parts
    learner.start(path)
    day = learner.open_day(DAYS[1])
    learner._learn_messages(day.session, np.array([100, 200]), 0.01)
    parts = changed_parts()
    assert "reader.layers" in parts and "reader.heads" in parts
    assert not any(part.startswith("answers") or part.startswith("summarizer") for part in parts)


def test_a_learned_slot_cannot_be_measured(configs):
    """The run stops instead of giving a result that is too good."""
    experiment = make_experiment(configs)
    plan = WeekPlan("bad", 0.01, (Learn(DAYS[1], 31), Measure(CONTINUOUS, DAYS[1], 31)))
    with pytest.raises(RuntimeError):
        experiment.run_plan(plan)


def test_the_future_is_never_read(configs):
    """Other messages and other answers after a slot: the predictions until this slot do not change."""
    plan = WeekPlan("short", 0.01, tuple(action for slot in range(28, 33) for action in
                                         [Measure(CONTINUOUS, DAYS[1], slot), Learn(DAYS[1], slot)]
                                         if slot >= 31 or isinstance(action, Learn)))
    first = make_experiment(configs)
    first.run_plan(plan)
    second = make_experiment(configs, predictions_dir=configs[0]["predictions_dir"] + "_2")
    day = second.learner.open_day(DAYS[1])
    cut = slot_bounds(DAYS[1], 32, 30)[0]
    row = int(np.searchsorted(day.session.times, cut))
    tokens = np.array(day.session.tokens)
    tokens[row:, 1:] = tokens[row:, 1:][::-1]
    day.session.tokens = tokens
    unknown = day.times + 60 * SECOND > cut
    day.classes = np.where(unknown[:, np.newaxis], 2 - day.classes, day.classes)
    second.run_plan(plan)
    old = read_version(first.config, "short", CONTINUOUS, PROJECT_ROOT)
    new = read_version(second.config, "short", CONTINUOUS, PROJECT_ROOT)
    before = old["times"] < cut
    assert before.sum() == 180
    assert np.array_equal(old["probabilities"][before], new["probabilities"][before])
    assert not np.array_equal(old["probabilities"][~before], new["probabilities"][~before])


def test_a_stopped_run_gives_the_same_predictions(configs, monkeypatch):
    """Stopped on Wednesday, then started again with a new process."""
    plan = plan_learning_week(configs[0], WINDOW, 0.01, WEEK)
    complete = make_experiment(configs)
    complete.run_plan(plan)
    changes = {"predictions_dir": configs[0]["predictions_dir"] + "_2",
               "checkpoint_dir": configs[0]["checkpoint_dir"] + "_2"}
    normal = PriceLearner.learn_slot

    def learn_with_a_stop(self, day_name, slot, message_rate):
        if (day_name, slot) == (DAYS[2], 32):
            raise KeyboardInterrupt
        normal(self, day_name, slot, message_rate)

    monkeypatch.setattr(PriceLearner, "learn_slot", learn_with_a_stop)
    with pytest.raises(KeyboardInterrupt):
        make_experiment(configs, **changes).run_plan(plan)
    monkeypatch.setattr(PriceLearner, "learn_slot", normal)
    second = make_experiment(configs, **changes)
    second.run_plan(plan)
    with np.load(predictions_path(complete.config, plan.name, PROJECT_ROOT)) as old, \
            np.load(predictions_path(second.config, plan.name, PROJECT_ROOT)) as new:
        for name in ["versions", "times", "classes", "probabilities"]:
            assert np.array_equal(old[name], new[name])


def test_the_whole_order(configs, monkeypatch):
    """Heads, frozen model, comparison with phase 9, tries, choice, test. Nothing is done twice."""
    config, price_config = configs
    experiment = make_experiment(configs, seconds_between_saves=999)
    plan = plan_frozen_week(config, WINDOW, WEEK)
    experiment.run_plan(plan)
    frozen = read_version(config, plan.name, FROZEN, PROJECT_ROOT)
    part = (frozen["times"], frozen["probabilities"][:, 0])
    path = prediction_path(price_config, "summaries", 10, PROJECT_ROOT)
    write_predictions(path, part, part, "")
    order = []
    normal = PriceExperiment.run_plan

    def run_and_note(self, plan):
        order.append(plan.name)
        normal(self, plan)

    def choose_and_note(*arguments):
        order.append("choice")
        return 0.01, {}

    monkeypatch.setattr(PriceExperiment, "run_plan", run_and_note)
    monkeypatch.setattr(price_experiment, "choose_message_rate", choose_and_note)
    experiment.run()
    assert order == ["frozen_" + WEEK, "continuous_rate0.0_" + WEEK, "continuous_rate0.01_" + WEEK, "choice",
                     "frozen_" + WEEK, "continuous_rate0.01_" + WEEK]
    write_predictions(path, (part[0], 1 - part[1]), part, "")
    with pytest.raises(RuntimeError):
        experiment.check_frozen()
