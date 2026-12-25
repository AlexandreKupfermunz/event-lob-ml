"""Tests of the pre-training: blocks, stop rule, learning rate, validation, and going on after a stop."""

import datetime
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.calendars.cme_sessions import build_session  # noqa: E402
from src.evaluation.token_loss import EVERY_MESSAGE, FIRST_OF_EVENT, find_event_starts  # noqa: E402
from src.tokenizer.fields import FIELD_NAMES, NONE_ID, SESSION_START  # noqa: E402
from src.tokenizer.token_file import write_session  # noqa: E402
from src.tokenizer.vocabulary import load_vocabulary, vocabulary_fingerprint  # noqa: E402
from src.training import pretraining_run  # noqa: E402
from src.training.blocks import draw_training_blocks, list_scored_blocks  # noqa: E402
from src.training.optimizer import find_learning_rate  # noqa: E402
from src.training.pretraining_results import read_result  # noqa: E402
from src.training.complete_validation import measure_complete_days, read_complete_days  # noqa: E402
from src.training.message_validation import ValidationDay  # noqa: E402
from src.training.pretraining_run import MessageSession, Pretraining  # noqa: E402
from src.training.sequences import cut_sequences  # noqa: E402
from src.training.stop_rule import StopRule  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
VOCABULARY_PATH = PROJECT_ROOT / "configs" / "tokenizer" / "vocabulary_v1.json"
VOCABULARY = load_vocabulary(VOCABULARY_PATH)
DAYS = ["2025-02-03", "2025-02-04", "2025-02-05"]


def write_random_session(folder, session_name, seed):
    """Random tokens of NQ and ES, every second from 09:00 New York."""
    generator = np.random.default_rng(seed)
    count = 700
    tokens = np.full((count, len(FIELD_NAMES)), NONE_ID, dtype=np.uint8)
    for column, field in enumerate(FIELD_NAMES):
        tokens[1:, column] = generator.integers(2, VOCABULARY.id_count(field), count - 1)
    tokens[0, FIELD_NAMES.index("action")] = VOCABULARY.category_id("action", SESSION_START)
    year, month, day = (int(text) for text in session_name.split("-"))
    session = build_session(datetime.date(year, month, day))
    times = session.open_ns + (15 * 3600 + np.arange(count) * 10) * 1_000_000_000
    write_session(folder, session_name, tokens, times,
                  {"vocabulary_sha256": vocabulary_fingerprint(VOCABULARY_PATH)})


@pytest.fixture
def config(tmp_path):
    """A very small training on random tokens."""
    for seed, day in enumerate(DAYS):
        write_random_session(tmp_path / "tokens", day, seed)
    return {
        "vocabulary_path": str(VOCABULARY_PATH), "tokens_dir": str(tmp_path / "tokens"),
        "checkpoint_dir": str(tmp_path / "saves"), "stream": "NQ", "training": DAYS[:2], "validation": DAYS[2],
        "windows": ["18:00", "03:00", "08:30", "09:30", "10:30", "16:00", "17:00"],
        "sizes": [{"name": "tiny", "width": 16, "layers": 1, "heads": 2}], "context": 16, "chained_heads": True,
        "sequences_per_step": 4, "most_passes": 2, "patience_passes": 2, "smallest_gain_bits": 0.005,
        "precision": "float32", "learning_rate": 0.01, "last_learning_rate_share": 0.1, "warm_up_steps": 3,
        "weight_decay": 0.01, "largest_gradient": 1.0, "seed": 1,
    }


def test_training_blocks_do_not_overlap():
    """A question is never seen twice in a pass, and no block goes after the end."""
    context = 10
    counts = [95, 203]
    blocks = draw_training_blocks(counts, context, 1, 0)
    for session, count in enumerate(counts):
        starts = np.sort(blocks[blocks[:, 0] == session, 1])
        assert (np.diff(starts) == context).all()
        assert starts[0] < context
        assert starts[-1] + context + 1 <= count
        assert count - 1 - len(starts) * context < 2 * context


def test_training_blocks_depend_on_the_pass_only():
    """The same pass gives the same blocks, another pass gives others."""
    first = draw_training_blocks([5000, 3000], 10, 1, 3)
    assert np.array_equal(first, draw_training_blocks([5000, 3000], 10, 1, 3))
    assert not np.array_equal(first[:50], draw_training_blocks([5000, 3000], 10, 1, 4)[:50])


@pytest.mark.parametrize("message_count", [9, 10, 12, 13, 14, 37, 100])
def test_each_question_is_scored_once(message_count):
    """With at least half a context of past, except in the first block."""
    context = 8
    scored = []
    for block in list_scored_blocks(message_count, context):
        assert 0 <= block.start <= message_count - context - 1
        if block.start > 0 and block.first_scored > 0:
            assert block.first_scored >= context // 2
        scored += range(block.start + block.first_scored, block.start + context)
    assert scored == list(range(message_count - 1))


def test_stop_rule():
    """A very small gain gives a better model, but does not make the training longer."""
    rule = StopRule(smallest_gain=0.1, patience=2)
    assert rule.add(5.0)
    assert rule.add(4.95)
    assert not rule.must_stop()
    assert rule.add(4.85)                       # 0.15 below 5.0: a real gain
    assert not rule.add(4.9)
    other = StopRule(smallest_gain=0.1, patience=2)
    other.restore(rule.read_state())
    assert not other.add(4.86)
    assert other.must_stop()
    assert other.best_loss == 4.85


def test_learning_rate():
    """Warm-up, highest value, then the last value."""
    settings = {"learning_rate": 1.0, "last_learning_rate_share": 0.1, "warm_up_steps": 10}
    assert find_learning_rate(settings, 0, 0.0) == pytest.approx(0.1)
    assert find_learning_rate(settings, 10, 0.0) == pytest.approx(1.0)
    assert find_learning_rate(settings, 500, 0.5) == pytest.approx(0.55)
    assert find_learning_rate(settings, 999, 1.0) == pytest.approx(0.1)


def test_validation_counts_every_message(config):
    """Every NQ message of the day once, and as many first messages as events."""
    training = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    day = training.validation_day
    table, _ = day.measure(training.model, "cpu", "float32")
    rows = day.session.rows.read_all()[1:]
    starts = find_event_starts(day.session.tokens, VOCABULARY)
    assert table.message_count() == len(rows)
    assert table.message_count(market_name="NQ", messages=EVERY_MESSAGE) == len(rows)
    assert table.message_count(messages=FIRST_OF_EVENT) == starts[rows].sum()


def test_merged_stream(config):
    """NQ + ES: every message of the two markets is measured once, and the training goes to the end."""
    config["stream"] = "NQ+ES"
    config["most_passes"] = 1
    training = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    training.run()
    table = read_result(config, "tiny", PROJECT_ROOT)["table"]
    tokens = training.validation_day.session.tokens
    assert table.message_count() == len(tokens) - 1
    for market_name in ["NQ", "ES"]:
        market_id = VOCABULARY.category_id("market", market_name)
        assert table.message_count(market_name=market_name) == (tokens[1:, 0] == market_id).sum()


def test_a_stopped_training_gives_the_same_model(config, monkeypatch):
    """Stopped in the middle of the second half pass, then started again: exactly the same weights."""
    complete = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    complete.run()
    config["checkpoint_dir"] = config["checkpoint_dir"] + "_2"
    stopped = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    normal_step = Pretraining._train_step

    def step_with_a_stop(self, blocks, progress):
        if self.step == complete.steps_of_pass // 2 + 3:
            raise KeyboardInterrupt
        return normal_step(self, blocks, progress)

    monkeypatch.setattr(Pretraining, "_train_step", step_with_a_stop)
    with pytest.raises(KeyboardInterrupt):
        stopped.run()
    monkeypatch.setattr(Pretraining, "_train_step", normal_step)
    second = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    assert second.restore()
    second.run()
    assert second.step == complete.step
    for name, weights in complete.model.state_dict().items():
        assert torch.equal(weights, second.model.state_dict()[name])
    assert [m["validation_bits"] for m in second.history] == [m["validation_bits"] for m in complete.history]
    result = read_result(config, "tiny", PROJECT_ROOT)
    assert result["is_finished"]
    assert result["table"].total() == pytest.approx(complete.stop_rule.best_loss)


def add_week_settings(config):
    """The settings of the long trainings: several validation days, more measures, and saves in the middle."""
    config["validation_days"] = [config.pop("validation"), DAYS[1]]
    config.update({"validation_blocks_per_day": 3, "measures_per_pass": 4, "steps_between_saves": 2})
    return config


def test_sample_of_several_days(config):
    """Same number of messages for each day, same blocks each time, and the loss of the complete day is close."""
    training = Pretraining(add_week_settings(config), "tiny", PROJECT_ROOT, "cpu")
    sample = training.validation_day
    table, past_loss = sample.measure(training.model, "cpu", "float32")
    assert table.message_count() == 2 * 3 * 8              # days, blocks, half a context
    assert past_loss.counts.tolist() == [6] * 16
    again = pretraining_run.open_validation(config, PROJECT_ROOT)
    assert np.array_equal(sample.sequences, again.sequences)
    # The scored messages of the sample are measured with exactly the same loss in the complete day.
    session = MessageSession(config, DAYS[2], PROJECT_ROOT)
    day = ValidationDay(config, session, DAYS[2], "NQ")
    day.blocks = sample.blocks[:3]
    sample.blocks = sample.blocks[:3]
    np.testing.assert_allclose(day.measure(training.model, "cpu", "float32")[0].sums,
                               sample.measure(training.model, "cpu", "float32")[0].sums, atol=1e-9)


def test_a_long_training_loses_only_a_few_steps(config, monkeypatch):
    """Stopped between two measures: it goes on from the last save, with the same weights and the same history."""
    add_week_settings(config)
    complete = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    complete.run()
    config["checkpoint_dir"] = config["checkpoint_dir"] + "_2"
    normal_step = Pretraining._train_step

    def step_with_a_stop(self, blocks, progress):
        if self.step == 11:
            raise KeyboardInterrupt
        return normal_step(self, blocks, progress)

    monkeypatch.setattr(Pretraining, "_train_step", step_with_a_stop)
    with pytest.raises(KeyboardInterrupt):
        Pretraining(config, "tiny", PROJECT_ROOT, "cpu").run()
    monkeypatch.setattr(Pretraining, "_train_step", normal_step)
    second = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    assert second.restore()
    assert second.step == 10
    second.run()
    for name, weights in complete.model.state_dict().items():
        assert torch.equal(weights, second.model.state_dict()[name])
    assert len(second.history) == 8                        # 2 passes, 4 measures
    for name in ["training_bits", "validation_bits", "step"]:
        assert [measure[name] for measure in second.history] == [measure[name] for measure in complete.history]


def test_saves_in_the_middle_change_nothing(config):
    """The same training with and without them."""
    first = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    first.run()
    other = dict(config, checkpoint_dir=config["checkpoint_dir"] + "_2", steps_between_saves=3)
    second = Pretraining(other, "tiny", PROJECT_ROOT, "cpu")
    second.run()
    for name, weights in first.model.state_dict().items():
        assert torch.equal(weights, second.model.state_dict()[name])


def test_complete_measure_of_every_day(config, capsys):
    """Every message of each day once, with the kept weights. A day is not measured twice."""
    add_week_settings(config)
    training = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    training.run()
    measure_complete_days(config, "tiny", PROJECT_ROOT, "cpu")
    tables = read_complete_days(config, "tiny", PROJECT_ROOT)
    assert list(tables) == config["validation_days"]
    for day_name, table in tables.items():
        assert table.message_count() == len(MessageSession(config, day_name, PROJECT_ROOT).rows) - 1
    capsys.readouterr()
    measure_complete_days(config, "tiny", PROJECT_ROOT, "cpu")
    assert capsys.readouterr().out == ""


def test_other_settings_are_refused(config):
    """Never go on with a save made with other settings."""
    config["most_passes"] = 1
    Pretraining(config, "tiny", PROJECT_ROOT, "cpu").run()
    config["learning_rate"] = 0.02
    with pytest.raises(ValueError):
        Pretraining(config, "tiny", PROJECT_ROOT, "cpu").restore()


def test_the_saves_are_complete(config):
    """No temporary file is left."""
    config["most_passes"] = 1
    training = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    training.run()
    names = sorted(path.name for path in training.folder.iterdir())
    assert names == [pretraining_run.BEST_FILE, pretraining_run.LAST_FILE]


def test_a_sequence_never_crosses_two_sessions(config):
    """So the jump between two weeks or two contracts is never seen, and [GAP] and [ROLL] are not needed."""
    training = Pretraining(config, "tiny", PROJECT_ROOT, "cpu")
    context = config["context"]
    blocks = draw_training_blocks([len(session.rows) for session in training.sessions], context, 1, 0)
    for session_number, start in blocks:
        session = training.sessions[session_number]
        sequence = cut_sequences(session.tokens, session.rows, np.array([start]), context)[0]
        rows = session.rows.read_all()[start:start + context + 1]
        assert len(rows) == context + 1
        assert np.array_equal(sequence, session.tokens[rows])
        # Row 0 is [SESSION_START]: it can only be the first message of a sequence.
        assert (rows[1:] > 0).all()
