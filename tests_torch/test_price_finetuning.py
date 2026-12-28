"""Tests of the transformer of phase 9 on several weeks, with and without the summaries of the older past."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.past_summaries import PastSummarizer  # noqa: E402
from src.training import price_finetuning  # noqa: E402
from src.training.decision_day import DecisionDay  # noqa: E402
from src.training.finetuning_run import FineTuning  # noqa: E402
from src.training.past_blocks import PastLayout  # noqa: E402
from src.training.price_check import check_model  # noqa: E402
from src.training.price_days import prediction_path, read_predictions  # noqa: E402
from src.training.price_finetuning import PriceFineTuning, SeveralDays  # noqa: E402
from src.training.pretraining_run import MessageSession, build_model, load_file, save_file  # noqa: E402
from tests_torch.test_finetuning import PROJECT_ROOT, SETTINGS, VOCABULARY, VOCABULARY_PATH  # noqa: E402
from tests_torch.test_pretraining import write_random_session  # noqa: E402

DAYS = {"training": ["2025-02-03", "2025-02-04"], "choice": ["2025-02-05", "2025-02-06"], "test": ["2025-02-07"]}
SMALL_PAST = {"block_sizes": [2, 4], "blocks_per_size": 3, "message_width": 8, "block_width": 8}
MODELS = {"messages": {"name": "messages", "start": "pretrained", "transformer_learning_rate": 0.001},
          "summaries": {"name": "summaries", "start": "pretrained", "transformer_learning_rate": 0.001,
                        "past": SMALL_PAST}}


class SmallDay(DecisionDay):
    """Random classes and features, at times of the random session."""

    def __init__(self, config, round_config, session_name, root):
        generator = np.random.default_rng(int(session_name[-1]))
        session = MessageSession(dict(SETTINGS, **config), session_name, root)
        times = np.asarray(session.times)[30:] + 1
        self.session_name = session_name
        self.horizons = config["horizons"]
        self.times = {horizon: times for horizon in self.horizons}
        self.classes = {horizon: generator.integers(0, 3, len(times)) for horizon in self.horizons}
        self.features = {horizon: generator.normal(size=(len(times), 6)) for horizon in self.horizons}


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A very small phase 9 on random tokens."""
    for days in DAYS.values():
        for day in days:
            write_random_session(tmp_path / "tokens", day, int(day[-1]))
    for module in [price_finetuning, price_finetuning.finetuning_run]:
        monkeypatch.setattr(module, "DecisionDay", SmallDay)
    monkeypatch.setattr(price_finetuning, "list_sessions", lambda config, role: DAYS[role])
    monkeypatch.setattr(price_finetuning, "is_compared", lambda config, name, times: np.arange(len(times)) % 9 == 0)
    model = build_model(SETTINGS, SETTINGS["size"], VOCABULARY)
    save_file({"description": SETTINGS, "model": model.state_dict()}, tmp_path / "start.pt")
    return {
        "vocabulary_path": str(VOCABULARY_PATH), "tokens_dir": str(tmp_path / "tokens"), "features_dir": "none",
        "labels_dir": "none", "checkpoint_dir": str(tmp_path / "saves"), "predictions_dir": str(tmp_path / "found"),
        "horizons": [10, 60], "barrier_multiple": 0.75, "training_weeks": ["2025-02-02"],
        "finetuning": {
            "checkpoint": str(tmp_path / "start.pt"), "decisions_per_step": 8, "seconds_between_decisions": 20,
            "seconds_between_choice_decisions": 40, "most_passes": 1, "measures_per_pass": 4, "patience_passes": 1,
            "precision": "float32", "answer_learning_rate": 0.01, "last_learning_rate_share": 0.1,
            "warm_up_steps": 3, "weight_decay": 0.01, "largest_gradient": 1.0, "seed": 1, "models": []},
    }


def make_summarizer(layout):
    """A small network of summaries, always with the same weights."""
    torch.manual_seed(1)
    return PastSummarizer([5, 6], layout, 8, 8, 16)


def test_a_summary_is_one_block_only():
    """Changing a message changes the summary of its block, and no other one."""
    layout = PastLayout((4, 4, 2, 2, 2))
    summarizer = make_summarizer(layout)
    tokens = torch.randint(1, 5, (1, layout.message_count, 2), dtype=torch.int32)
    numbers = torch.zeros((1, 5, 3))
    changed = tokens.clone()
    changed[0, 9] = 1 + tokens[0, 9] % 4
    difference = (summarizer(tokens, numbers) - summarizer(changed, numbers)).abs().sum(dim=2)[0]
    assert difference.shape == (5,)
    assert (difference > 0).tolist() == [False, False, True, False, False]


def test_missing_messages_do_not_count():
    """A block that is half empty has the mean of its real messages, whatever the size of the block."""
    summarizer = make_summarizer(PastLayout((4,)))
    small = make_summarizer(PastLayout((2,)))
    real = torch.tensor([[[1, 2], [3, 4]]], dtype=torch.int32)
    padded = torch.cat([torch.zeros((1, 2, 2), dtype=torch.int32), real], dim=1)
    numbers = torch.zeros((1, 1, 3))
    half = summarizer.to_vector.weight.shape[1] // 2
    with torch.no_grad():
        summarizer.to_vector.weight[:, half:] = 0            # the mean only: the largest value is at least 0
        small.load_state_dict(summarizer.state_dict())
    torch.testing.assert_close(summarizer(padded, numbers), small(real, numbers))


def test_several_days_are_read_as_one():
    """Batches can start in one day and end in the next one."""
    class Day:
        def __init__(self, first):
            self.first = first

        def read(self, decisions, is_mirrored):
            return np.asarray(decisions) + self.first, np.asarray(decisions)

    days = SeveralDays([Day(0), Day(100), Day(200)], [3, 2, 4])
    values, places = days.read(np.arange(1, 7), 0)
    assert values.tolist() == [1, 2, 100, 101, 200, 201]
    assert places.tolist() == [1, 2, 0, 1, 0, 1]


def test_the_old_past_is_just_before_the_recent_messages(config):
    """The blocks and the last messages together are the messages of the file, normal and mirrored."""
    run = PriceFineTuning(config, MODELS["summaries"], PROJECT_ROOT, "cpu")
    session = MessageSession(run.settings, DAYS["training"][0], PROJECT_ROOT)
    rows = session.rows.read_all()
    times = np.asarray(session.times)[rows[[40, 60]]] + 1
    messages = run._open_messages(DAYS["training"][0], times, True)
    for is_mirrored in [0, 1]:
        recent, past, numbers = messages.read(np.arange(2), is_mirrored)
        assert recent.shape[1] == 8 and past.shape[1] == 18 and numbers.shape == (2, 6, 3)
        everything = np.concatenate([past, recent], axis=1)
        expected = np.asarray(session.tokens)[rows]
        if is_mirrored == 1:
            expected = price_finetuning.mirror_tokens(expected, session.vocabulary)
        for place, last in enumerate([40, 60]):
            assert np.array_equal(everything[place], expected[last - 25:last + 1][:, messages.columns])


@pytest.mark.parametrize("name", ["messages", "summaries"])
def test_a_stopped_run_gives_the_same_predictions(config, name, monkeypatch):
    """Every compared decision has a prediction, and a stop changes nothing."""
    complete = PriceFineTuning(config, MODELS[name], PROJECT_ROOT, "cpu")
    complete.train()
    complete.write_predictions()
    assert complete.is_finished
    other = dict(config, checkpoint_dir=config["checkpoint_dir"] + "_2",
                 predictions_dir=config["predictions_dir"] + "_2")
    normal_step = FineTuning._train_step

    def step_with_a_stop(self, examples, progress):
        if self.step == complete.step // 2 + 1:
            raise KeyboardInterrupt
        return normal_step(self, examples, progress)

    monkeypatch.setattr(FineTuning, "_train_step", step_with_a_stop)
    with pytest.raises(KeyboardInterrupt):
        PriceFineTuning(other, MODELS[name], PROJECT_ROOT, "cpu").train()
    monkeypatch.setattr(FineTuning, "_train_step", normal_step)
    second = PriceFineTuning(other, MODELS[name], PROJECT_ROOT, "cpu")
    assert second.restore() and second.step > 0
    second.train()
    second.write_predictions()
    for horizon in config["horizons"]:
        first_file = read_predictions(prediction_path(config, name, horizon, PROJECT_ROOT))
        second_file = read_predictions(prediction_path(other, name, horizon, PROJECT_ROOT))
        assert np.array_equal(first_file["test"], second_file["test"])
        assert len(first_file["test"]) == len(first_file["test_times"]) == -(-(700 - 30) // 9)
        assert len(first_file["choice"]) == 2 * -(-(700 - 30) // 9)
        np.testing.assert_allclose(first_file["test"].sum(axis=1), 1, atol=1e-5)


def test_the_two_models_start_with_the_same_transformer(config):
    """The pre-trained weights do not change when the summaries are added."""
    saved = load_file(config["finetuning"]["checkpoint"])["model"]
    for model_config in MODELS.values():
        reader = PriceFineTuning(config, model_config, PROJECT_ROOT, "cpu").model.reader.state_dict()
        assert all(torch.equal(weights, saved[name]) for name, weights in reader.items())


def test_the_new_parts_learn_faster(config):
    """The summaries are new: they have the learning rate of the answers."""
    run = PriceFineTuning(config, MODELS["summaries"], PROJECT_ROOT, "cpu")
    table = run.model.summarizer.tables[0].weight
    rates = [group["highest_rate"] for group in run.optimizer.param_groups
             if any(weights is table for weights in group["params"])]
    assert rates == [0.01]


def test_the_check_before_the_long_training(config):
    """The same device twice: no difference, and a few decisions are learned by heart."""
    difference, first_loss, last_loss, seconds = check_model(config, MODELS["summaries"], PROJECT_ROOT, "cpu")
    assert difference == 0
    assert last_loss < first_loss
    assert seconds > 0
