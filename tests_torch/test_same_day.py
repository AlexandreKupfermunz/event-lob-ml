"""Tests of the same-day test with PyTorch: measures, a stop in the middle, the whole test on random tokens."""

import datetime

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.calendars.cme_sessions import build_session  # noqa: E402
from src.calendars.weeks import list_week_sessions  # noqa: E402
from src.continual import same_day_experiment as experiment_module  # noqa: E402
from src.continual.same_day_experiment import SameDayExperiment  # noqa: E402
from src.continual.same_day_measures import SameDayMeasures  # noqa: E402
from src.continual.same_day_plan import (CONTINUOUS, NIGHTLY, WEEK, Learn, Measure, RunPlan, plan_day,  # noqa: E402
                                         plan_measure_week, plan_week)
from src.continual.setting_choice import Setting  # noqa: E402
from src.continual.timeline_run import TimelineRun  # noqa: E402
from src.evaluation.same_day_report import build_report, list_missing_runs  # noqa: E402
from src.tokenizer.fields import FIELD_NAMES, NONE_ID, SESSION_START  # noqa: E402
from src.tokenizer.token_file import write_session  # noqa: E402
from src.tokenizer.vocabulary import vocabulary_fingerprint  # noqa: E402
from src.training.pretraining_run import MessageSession, build_model  # noqa: E402
from tests_torch.test_pretraining import PROJECT_ROOT, VOCABULARY, VOCABULARY_PATH  # noqa: E402

TINY = {"name": "tiny", "width": 16, "layers": 1, "heads": 2}
WEEKS = ["2026-04-19", "2026-06-07"]


def write_whole_day(folder, day, seed):
    """Random NQ and ES tokens during the 23 hours, more or less messages from one day to another."""
    generator = np.random.default_rng(seed)
    session = build_session(datetime.date.fromisoformat(day))
    count = 2000 + 400 * (seed % 3)
    times = np.sort(generator.integers(session.open_ns, session.close_ns, count))
    tokens = np.full((count, len(FIELD_NAMES)), NONE_ID, dtype=np.uint8)
    for column, field in enumerate(FIELD_NAMES):
        tokens[1:, column] = generator.integers(2, VOCABULARY.id_count(field), count - 1)
    tokens[0, FIELD_NAMES.index("action")] = VOCABULARY.category_id("action", SESSION_START)
    write_session(folder, day, tokens, times, {"vocabulary_sha256": vocabulary_fingerprint(VOCABULARY_PATH)})


@pytest.fixture
def small(tmp_path):
    """A very small test: random tokens, random first weights."""
    seed = 0
    for sunday in WEEKS:
        for day in list_week_sessions(datetime.date.fromisoformat(sunday)):
            write_whole_day(tmp_path / "tokens", day, seed)
            seed += 1
    config = {
        "vocabulary_path": str(VOCABULARY_PATH), "tokens_dir": str(tmp_path / "tokens"),
        "start_path": str(tmp_path / "start.pt"), "checkpoint_dir": str(tmp_path / "saves"),
        "measures_dir": str(tmp_path / "measures"), "stream": "NQ", "context": 4, "chained_heads": True,
        "slot_minutes": 30, "measure_from": "09:30", "measure_until": "16:00", "sequences_per_step": 2,
        "precision": "float32", "weight_decay": 0.01, "largest_gradient": 1.0, "warm_up_steps": 3, "seed": 1,
        "seconds_between_saves": 0, "learning_rates": [0.001, 0.01], "passes": [1], "settings_week": WEEKS[0],
        "measure_week": WEEKS[1], "smallest_gain_bits": 0.01, "noise_bits": 0.003, "block_minutes": 15,
        "draw_count": 100, "draw_seed": 1,
    }
    model = build_model(config, TINY, VOCABULARY)
    torch.save({"model": model.state_dict(), "description": {"size": TINY}}, tmp_path / "start.pt")
    return config


def make_opener(config):
    """Opens each day once."""
    sessions = {}

    def open_day(day):
        if day not in sessions:
            sessions[day] = MessageSession(config, day, PROJECT_ROOT)
        return sessions[day]
    return open_day


def make_run(config, plan):
    """A run on the CPU."""
    return TimelineRun(config, plan, make_opener(config), PROJECT_ROOT, "cpu")


def test_a_measure_counts_every_message(small):
    """Same mean as a plain loop: one message at a time, its past, then its loss."""
    day = "2026-06-10"
    slots = [31, 32, 33]
    run = make_run(small, RunPlan("plain", None, tuple(Measure("frozen", day, slot) for slot in slots)))
    run.run()
    session = make_opener(small)(day)
    rows = session.rows.read_all()
    tokens = np.asarray(session.tokens)[rows]
    times = np.asarray(session.times)[rows]
    start = build_session(datetime.date(2026, 6, 10)).open_ns
    half_hour = 1800 * 1_000_000_000
    total_count = 0
    for slot, record in zip(slots, run.records):
        in_slot = (times >= start + slot * half_hour) & (times < start + (slot + 1) * half_hour)
        assert np.sum(record["counts"]) == in_slot.sum()
        assert np.sum(record["sums"]) == pytest.approx(np.sum(record["field_sums"]))
        last_before = tokens[np.flatnonzero(in_slot) - 1, FIELD_NAMES.index("is_last_in_event")]
        assert np.sum(record["counts"], axis=0)[1] == (last_before == VOCABULARY.category_id("is_last_in_event",
                                                                                              "yes")).sum()
        assert len(record["block_numbers"]) == 2
        total_count += in_slot.sum()
    assert total_count > 20


def test_learning_changes_the_model_and_the_future_is_refused(small):
    """A measure of a slot that was learned stops the run."""
    day = "2026-06-10"
    setting = Setting(0.01, 1)
    good = make_run(small, RunPlan("good", setting, (Learn(day, 30), Measure("today", day, 31))))
    before = {name: weights.clone() for name, weights in good.model.state_dict().items()}
    good.run()
    assert any(not torch.equal(weights, good.model.state_dict()[name]) for name, weights in before.items())
    bad = make_run(small, RunPlan("bad", setting, (Learn(day, 31), Measure("today", day, 31))))
    with pytest.raises(RuntimeError):
        bad.run()


def test_the_loss_does_not_read_the_future(small):
    """The messages after a slot are changed: the measures until this slot stay exactly the same."""
    plan = plan_day(small, "today", Setting(0.01, 1), "2026-06-09", "2026-06-10")
    first = make_run(small, plan)
    first.run()
    changed = make_run(dict(small, checkpoint_dir=small["checkpoint_dir"] + "_2"), plan)
    session = changed.open_day("2026-06-10")
    tokens = np.array(session.tokens)
    cut = np.searchsorted(session.times, build_session(datetime.date(2026, 6, 10)).open_ns
                          + 36 * 1800 * 1_000_000_000)
    tokens[cut:, 1:] = tokens[cut:, 1:][::-1]
    session.tokens = tokens
    changed.run()
    for old, new in zip(first.records, changed.records):
        if old["slot"] < 36:
            assert old == new
    assert first.records[-1]["sums"] != changed.records[-1]["sums"]


def test_a_stopped_run_gives_the_same_measures(small, monkeypatch):
    """Stopped in the middle of the week, then started again."""
    plan = plan_week(small, Setting(0.01, 1), WEEKS[1])
    complete = make_run(small, plan)
    complete.run()
    other = dict(small, checkpoint_dir=small["checkpoint_dir"] + "_2", measures_dir=small["measures_dir"] + "_2")
    normal_learn = TimelineRun._learn

    def learn_with_a_stop(self, action):
        if action == Learn("2026-06-10", 35):
            raise KeyboardInterrupt
        normal_learn(self, action)

    monkeypatch.setattr(TimelineRun, "_learn", learn_with_a_stop)
    with pytest.raises(KeyboardInterrupt):
        make_run(other, plan).run()
    monkeypatch.setattr(TimelineRun, "_learn", normal_learn)
    second = make_run(other, plan)
    assert second.restore()
    assert 0 < second.next_action < len(plan.actions)
    second.run()
    assert second.records == complete.records
    for name, weights in complete.model.state_dict().items():
        assert torch.equal(weights, second.model.state_dict()[name])


def test_nightly_and_continuous_start_the_day_with_the_same_weights(small):
    """The first measured slot of nightly = the weights after the days before, found again by hand."""
    plan = plan_week(small, Setting(0.01, 1), WEEKS[1])
    run = make_run(small, plan)
    run.run()
    monday = [action for action in plan.actions if isinstance(action, Learn) and action.day == "2026-06-08"]
    short = make_run(small, RunPlan("short", plan.setting, tuple(monday) + (Measure("check", "2026-06-09", 40),)))
    short.run()
    nightly = [record for record in run.records if record["version"] == NIGHTLY and record["day"] == "2026-06-09"
               and record["slot"] == 40][0]
    continuous = [record for record in run.records if record["version"] == CONTINUOUS
                  and record["day"] == "2026-06-09" and record["slot"] == 40][0]
    assert nightly["sums"] == short.records[0]["sums"]
    assert continuous["sums"] != nightly["sums"]


def test_the_whole_test(small, monkeypatch):
    """The measure week is opened only after the choice, nothing is done twice, and the report is complete."""
    small["seconds_between_saves"] = 999
    opened = []
    normal_open = SameDayExperiment.open_day
    normal_choice = experiment_module.choose_settings

    def open_and_note(self, day):
        opened.append(day)
        return normal_open(self, day)

    def choose_and_note(*arguments):
        opened.append("choice")
        return normal_choice(*arguments)

    monkeypatch.setattr(SameDayExperiment, "open_day", open_and_note)
    monkeypatch.setattr(experiment_module, "choose_settings", choose_and_note)
    SameDayExperiment(small, PROJECT_ROOT, "cpu").run()
    assert opened.index("choice") < min(opened.index(day) for day in opened if day.startswith("2026-06"))

    measures = SameDayMeasures(PROJECT_ROOT / small["measures_dir"])
    assert list_missing_runs(small, measures) == []
    report = build_report(small, measures)
    assert "nan" not in report and "n/a" not in report
    plans = plan_measure_week(small, normal_choice(small, measures.bits))
    blocks = {name: [measures.read(plan)["blocks"] for plan in plans[name]] for name in ["today", "yesterday"]}
    assert blocks["today"] == blocks["yesterday"]

    def no_run(self):
        raise AssertionError("A run was done again")

    monkeypatch.setattr(TimelineRun, "run", no_run)
    SameDayExperiment(small, PROJECT_ROOT, "cpu").run()
    measures.path(plans[WEEK][0]).unlink()
    assert list_missing_runs(small, SameDayMeasures(measures.folder)) == [plans[WEEK][0].name]
    with pytest.raises(ValueError):
        SameDayExperiment(dict(small, warm_up_steps=9), PROJECT_ROOT, "cpu").run()

