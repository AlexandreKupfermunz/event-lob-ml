"""Tests of the writer of price steps, of the drawn futures, and of the training."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.labels.price_steps import Steps  # noqa: E402
from src.models.future_drawing import draw_classes  # noqa: E402
from src.models.step_writer import StepWriter  # noqa: E402
from src.tokenizer.step_words import NOT_FINISHED, StepWords, write_words  # noqa: E402
from src.training import step_finetuning  # noqa: E402
from src.training.finetuning_run import FineTuning  # noqa: E402
from src.training.price_days import prediction_path, read_predictions  # noqa: E402
from src.training.price_finetuning import PriceFineTuning  # noqa: E402
from src.training.step_config import complete_config  # noqa: E402
from src.training.step_finetuning import StepFineTuning  # noqa: E402
from src.training.step_words_data import DecisionWords, build_word_batch  # noqa: E402
from tests_torch.test_finetuning import PROJECT_ROOT  # noqa: E402
from tests_torch.test_price_finetuning import MODELS, SmallDay, config  # noqa: E402, F401

WRITER = {"width": 8, "futures_per_control": 20, "futures": 50, "draw_seed": 1}


def make_steps(times_ns, seed=1):
    """Random walks between two barriers, with random times."""
    generator = np.random.default_rng(seed)
    counts, is_up, shares, overshoots = [], [], [], []
    for _ in times_ns:
        line = 0
        count = 0
        while abs(line) < 4 and generator.random() > 0.05:
            up = generator.random() > 0.5
            line = line + 2 * int(up) - 1
            count = count + 1
            is_up.append(up)
            shares.append(generator.beta(0.5, 3))
            overshoots.append(generator.random() * 1.2)
        counts.append(count)
    return Steps(np.asarray(times_ns), np.array(counts), np.array(is_up), np.array(shares, dtype=np.float32),
                 np.array(overshoots, dtype=np.float32))


@pytest.fixture
def data():
    """(words, decisions) of 200 random paths."""
    steps = make_steps(np.arange(200))
    words = StepWords.fit(steps.time_shares)
    return words, DecisionWords(steps, words, steps.times_ns), steps


def make_writer(seed=1):
    """A small writer with random answers."""
    torch.manual_seed(seed)
    writer = StepWriter(5, 8)
    for answer in [writer.time_answer, writer.direction_answer, writer.overshoot_answer]:
        torch.nn.init.normal_(answer.weight, std=0.5)
    return writer


def test_the_words_of_a_decision(data):
    """The lines and the last word are right, and the mirror only exchanges up and down."""
    _, decisions, steps = data
    lines = steps.last_lines()
    for place in range(200):
        row = decisions.read(place, 0)
        mirror = decisions.read(place, 1)
        is_finished = abs(lines[place]) == 4
        assert len(row["times"]) == steps.counts[place] + int(not is_finished)
        assert (row["times"][-1] == NOT_FINISHED) == (not is_finished)
        count = steps.counts[place]
        assert np.array_equal(row["directions"][:count], 1 - mirror["directions"][:count])
        assert np.array_equal(row["lines"], -mirror["lines"]) and np.array_equal(row["times"], mirror["times"])
        assert row["time_left"][0] == 1 and np.all(np.diff(row["time_left"]) <= 0)


def test_a_word_never_reads_the_next_ones(data):
    """Other words after place 2 change no loss before it. Empty words do not count."""
    _, decisions, steps = data
    writer = make_writer()
    long_ones = np.flatnonzero(steps.counts >= 6)[:2]
    rows = [decisions.read(place, 0) for place in long_ones]
    context = torch.ones((1, 5))

    def first_losses(row, count):
        short = {name: values[:count] for name, values in row.items()}
        return writer.word_losses(context, build_word_batch([short], "cpu"))

    other = {name: np.concatenate([rows[0][name][:3], rows[1][name][3:]]) for name in rows[0]}
    whole = writer.word_losses(context, build_word_batch([rows[0]], "cpu")).sum()
    assert torch.equal(first_losses(rows[0], 3), first_losses(other, 3))
    assert not torch.isclose(whole, writer.word_losses(context, build_word_batch([other], "cpu")).sum())
    both = writer.word_losses(context.repeat(2, 1), build_word_batch(rows, "cpu")).sum()
    alone = sum(writer.word_losses(context, build_word_batch([row], "cpu")).sum() for row in rows)
    torch.testing.assert_close(both, alone)


def draw_by_hand(writer, context, time_values, generator):
    """One future, word after word, with the functions of the writer only."""
    memory, fixed_input = writer.start(context)
    last = [0, 0, 0]
    line = 0
    left = 1.0
    while abs(line) < 4:
        numbers = [torch.tensor([value]) for value in last + [line]]
        memory = writer.advance(memory, fixed_input, *numbers, torch.tensor([left], dtype=torch.float32))
        time = pick(writer.time_answer(memory), generator)
        if time == NOT_FINISHED:
            return 1
        direction = pick(writer.score_direction(memory, torch.tensor([time])), generator)
        overshoot = pick(writer.score_overshoot(memory, torch.tensor([time]), torch.tensor([direction])), generator)
        left = left * (1 - np.interp(generator.random() * 100, np.arange(101), time_values[time]))
        line = line + 2 * direction - 1
        last = [time + 1, direction + 1, overshoot + 1]
    return int(line > 0) * 2


def pick(scores, generator):
    """One case, with the probabilities of the scores."""
    shares = torch.softmax(scores[0].double(), dim=0).numpy()
    return int(generator.choice(len(shares), p=shares / shares.sum()))


def test_the_drawn_futures_follow_the_writer(data):
    """Same shares as futures written one by one, and the futures of two decisions are never mixed."""
    words, _, _ = data
    writer = make_writer()
    contexts = torch.stack([torch.ones(5), -torch.ones(5)])
    with torch.no_grad():
        counts = draw_classes(writer, contexts, torch.from_numpy(words.time_values), 20_000,
                              torch.Generator().manual_seed(1)).numpy()
        generator = np.random.default_rng(1)
        assert counts.sum(axis=1).tolist() == [20_000, 20_000]
        for place in range(2):
            found = [draw_by_hand(writer, contexts[place:place + 1], words.time_values, generator)
                     for _ in range(1500)]
            shares = np.bincount(found, minlength=3) / 1500
            np.testing.assert_allclose(counts[place] / 20_000, shares, atol=0.05)
    assert np.abs(counts[0] - counts[1]).max() > 200


@pytest.fixture
def step_config(config, tmp_path, monkeypatch):  # noqa: F811
    """The very small phase 9, with price steps."""
    monkeypatch.setattr(step_finetuning, "read_session_steps",
                        lambda settings, name, horizon, root: make_steps(
                            SmallDay(settings, None, name, PROJECT_ROOT).times[horizon], horizon))
    words = {horizon: StepWords.fit(make_steps(np.arange(2000)).time_shares) for horizon in config["horizons"]}
    write_words(words, "test", tmp_path / "words.json")
    config["finetuning"]["models"] = [MODELS["summaries"]]
    return complete_config({"direct_model": "summaries", "writer": WRITER, "words_path": str(tmp_path / "words.json"),
                            "steps_dir": "none"}, config)


def test_the_start_is_the_one_of_the_direct_answer(step_config):
    """Same transformer, same summaries, same examples. The writers learn with the rate of the new parts."""
    direct = PriceFineTuning(step_config, MODELS["summaries"], PROJECT_ROOT, "cpu")
    run = StepFineTuning(step_config, step_config["finetuning"]["models"][0], PROJECT_ROOT, "cpu")
    for part in ["reader", "summarizer", "norm"]:
        expected = getattr(direct.model, part).state_dict()
        found = getattr(run.model, part).state_dict()
        assert all(torch.equal(weights, found[name]) for name, weights in expected.items())
    weights = run.model.writers[1].time_answer.weight
    rates = [group["highest_rate"] for group in run.optimizer.param_groups
             if any(other is weights for other in group["params"])]
    assert rates == [0.01]


def test_a_stopped_run_gives_the_same_predictions(step_config, monkeypatch):
    """Training, controls with drawn futures, and predictions. A stop changes nothing."""
    model_config = step_config["finetuning"]["models"][0]
    complete = StepFineTuning(step_config, model_config, PROJECT_ROOT, "cpu")
    complete.train()
    complete.write_predictions()
    losses = [measure["training_loss"] for measure in complete.history]
    assert complete.is_finished and losses[-1] < losses[0]
    other = dict(step_config, checkpoint_dir=step_config["checkpoint_dir"] + "_2",
                 predictions_dir=step_config["predictions_dir"] + "_2")
    normal_step = FineTuning._train_step

    def step_with_a_stop(self, examples, progress):
        if self.step == complete.step // 2 + 1:
            raise KeyboardInterrupt
        return normal_step(self, examples, progress)

    monkeypatch.setattr(FineTuning, "_train_step", step_with_a_stop)
    with pytest.raises(KeyboardInterrupt):
        StepFineTuning(other, model_config, PROJECT_ROOT, "cpu").train()
    monkeypatch.setattr(FineTuning, "_train_step", normal_step)
    second = StepFineTuning(other, model_config, PROJECT_ROOT, "cpu")
    assert second.restore() and second.step > 0
    second.train()
    second.write_predictions()
    for horizon in step_config["horizons"]:
        first_file = read_predictions(prediction_path(step_config, "steps", horizon, PROJECT_ROOT))
        second_file = read_predictions(prediction_path(other, "steps", horizon, PROJECT_ROOT))
        assert np.array_equal(first_file["test"], second_file["test"])
        np.testing.assert_allclose(first_file["test"].sum(axis=1), 1, atol=1e-5)
        assert first_file["test"].min() > 0
