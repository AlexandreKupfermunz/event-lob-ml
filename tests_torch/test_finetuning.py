"""Tests of the fine-tuning: the model, the mirror of the classes, and going on after a stop."""

import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.decision_transformer import DecisionTransformer  # noqa: E402
from src.tokenizer.fields import FIELD_COLUMNS  # noqa: E402
from src.tokenizer.mirror import mirror_tokens  # noqa: E402
from src.tokenizer.vocabulary import load_vocabulary  # noqa: E402
from src.training import finetuning_run  # noqa: E402
from src.training.decision_day import DecisionDay  # noqa: E402
from src.training.finetuning_run import DayMessages, FineTuning, class_losses  # noqa: E402
from src.training.pretraining_run import MessageSession, build_model, load_file, save_file  # noqa: E402
from src.training.stream_fields import list_input_fields  # noqa: E402
from tests_torch.test_pretraining import write_random_session  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
VOCABULARY_PATH = PROJECT_ROOT / "configs" / "tokenizer" / "vocabulary_v1.json"
VOCABULARY = load_vocabulary(VOCABULARY_PATH)
SETTINGS = {"seed": 1, "stream": "NQ", "context": 8, "chained_heads": True, "precision": "float32",
            "size": {"name": "tiny", "width": 16, "layers": 1, "heads": 2}}
DECISION_COUNT = 160


class SmallDay(DecisionDay):
    """Random classes and features."""

    def __init__(self, config, round_config, session_name, root):
        generator = np.random.default_rng(len(session_name) + int(session_name[-1]))
        self.session_name = session_name
        self.horizons = config["horizons"]
        times = np.arange(DECISION_COUNT)
        self.times = {horizon: times for horizon in self.horizons}
        self.classes = {horizon: generator.integers(0, 3, DECISION_COUNT) for horizon in self.horizons}
        self.features = {horizon: generator.normal(size=(DECISION_COUNT, 6)) for horizon in self.horizons}


class SmallMessages:
    """Random messages. The mirrored ones are different numbers."""

    def __init__(self, settings, session_name, decision_times, with_mirror, root):
        generator = np.random.default_rng(int(session_name[-1]))
        model = build_model(settings, settings["size"], VOCABULARY)
        fields = [generator.integers(0, table.num_embeddings, (2, DECISION_COUNT, 8)) for table in model.input_tables]
        self.values = np.stack(fields, axis=3).astype(np.uint8)

    def read(self, decisions, is_mirrored):
        return self.values[is_mirrored][decisions]


@pytest.fixture
def run_config(tmp_path, monkeypatch):
    """A very small training on random numbers."""
    monkeypatch.setattr(finetuning_run, "DecisionDay", SmallDay)
    monkeypatch.setattr(finetuning_run, "DayMessages", SmallMessages)
    model = build_model(SETTINGS, SETTINGS["size"], VOCABULARY)
    save_file({"description": SETTINGS, "model": model.state_dict()}, tmp_path / "start.pt")
    config = {
        "vocabulary_path": str(VOCABULARY_PATH), "tokens_dir": "tokens", "checkpoint_dir": str(tmp_path / "saves"),
        "predictions_dir": str(tmp_path / "predictions"), "horizons": [10, 60], "decisions_per_step": 8,
        "seconds_between_decisions": 5, "most_passes": 2, "patience_passes": 2, "precision": "float32",
        "answer_learning_rate": 0.01, "last_learning_rate_share": 0.1, "warm_up_steps": 3, "weight_decay": 0.01,
        "largest_gradient": 1.0, "seed": 1,
    }
    round_config = {"name": "1", "checkpoint": str(tmp_path / "start.pt"), "training": ["day1", "day2"],
                    "validation": "day3", "test": "day4"}
    return config, round_config


def start_run(run_config, model_name="finetuned", start="pretrained"):
    """A new run, or the same one again."""
    config, round_config = run_config
    model_config = {"name": model_name, "start": start, "transformer_learning_rate": 0.001}
    return FineTuning(config, model_config, round_config, PROJECT_ROOT, "cpu")


def test_first_answer_and_last_message():
    """The first answer is 1/3 everywhere. After that, only the state of the last message is used."""
    model = DecisionTransformer(build_model(SETTINGS, SETTINGS["size"], VOCABULARY), [10, 60], 6)
    messages = torch.ones((4, 8, len(model.reader.input_tables)), dtype=torch.int32)
    probabilities = torch.softmax(model(messages, torch.zeros((4, 2, 6))), dim=2)
    assert probabilities.shape == (4, 2, 3)
    np.testing.assert_allclose(probabilities.detach().numpy(), 1 / 3, atol=1e-6)


def test_class_losses():
    """Mean of -log(probability of what happened), for each horizon."""
    probabilities = np.array([[[0.5, 0.25, 0.25], [0.1, 0.8, 0.1]]])
    np.testing.assert_allclose(class_losses(probabilities, np.array([[0, 1]])), [-np.log(0.5), -np.log(0.8)])


def test_two_learning_rates(run_config):
    """Every weight is in one group only, and the answers learn faster."""
    run = start_run(run_config)
    groups = run.optimizer.param_groups
    numbers = [id(weights) for group in groups for weights in group["params"]]
    assert len(numbers) == len(set(numbers)) == len(list(run.model.parameters()))
    answer = run.model.answers[0].weight
    table = run.model.reader.input_tables[0].weight
    for group in groups:
        if any(weights is answer for weights in group["params"]):
            assert group["highest_rate"] == 0.01
        if any(weights is table for weights in group["params"]):
            assert group["highest_rate"] == 0.001


def test_the_start_of_the_two_models(run_config):
    """The control does not have the pre-trained weights."""
    saved = load_file(run_config[1]["checkpoint"])["model"]["input_tables.0.weight"]
    saved_other = saved + 1
    content = load_file(run_config[1]["checkpoint"])
    content["model"]["input_tables.0.weight"] = saved_other
    save_file(content, run_config[1]["checkpoint"])
    assert torch.equal(start_run(run_config).model.reader.input_tables[0].weight, saved_other)
    assert torch.equal(start_run(run_config, "control", "random").model.reader.input_tables[0].weight, saved)


def test_mirrored_examples_have_mirrored_classes(run_config):
    """A mirrored example with "up" must teach "down": checked with the gradient of the bias."""
    seen = {}
    for is_mirrored in [0, 1]:
        run = start_run(run_config)
        run._load_training()
        run.training_classes = [np.full((DECISION_COUNT, 2), 2) for _ in range(2)]
        examples = np.array([[0, is_mirrored, decision] for decision in range(8)])
        run._train_step(examples, 0.0)
        seen[is_mirrored] = run.model.answers[0].bias.detach().numpy()
    assert np.argmax(seen[0]) == 2
    assert np.argmax(seen[1]) == 0


def test_a_stopped_run_gives_the_same_model(run_config, monkeypatch):
    """Stopped between two saves, then started again: same weights and same predictions."""
    complete = start_run(run_config)
    complete.train()
    complete.write_predictions()
    config, round_config = run_config
    other_config = ({**config, "checkpoint_dir": config["checkpoint_dir"] + "_2",
                     "predictions_dir": config["predictions_dir"] + "_2"}, round_config)
    stopped = start_run(other_config)
    normal_step = FineTuning._train_step

    def step_with_a_stop(self, examples, progress):
        if self.step == 6:
            raise KeyboardInterrupt
        return normal_step(self, examples, progress)

    monkeypatch.setattr(FineTuning, "_train_step", step_with_a_stop)
    with pytest.raises(KeyboardInterrupt):
        stopped.train()
    monkeypatch.setattr(FineTuning, "_train_step", normal_step)
    second = start_run(other_config)
    assert second.restore()
    second.train()
    second.write_predictions()
    assert second.step == complete.step
    for name, weights in complete.model.state_dict().items():
        assert torch.equal(weights, second.model.state_dict()[name])
    first_file = np.load(pathlib.Path(config["predictions_dir"]) / "finetuned_round1_10s.npz")
    second_file = np.load(pathlib.Path(other_config[0]["predictions_dir"]) / "finetuned_round1_10s.npz")
    assert np.array_equal(first_file["test"], second_file["test"])
    assert first_file["test"].shape == (DECISION_COUNT, 3)


def test_messages_are_read_in_the_file(tmp_path):
    """The context of each decision, normal and mirrored, is the one of the complete day in memory."""
    write_random_session(tmp_path / "tokens", "2025-02-03", 3)
    settings = dict(SETTINGS, vocabulary_path=str(VOCABULARY_PATH), tokens_dir=str(tmp_path / "tokens"))
    session = MessageSession(settings, "2025-02-03", PROJECT_ROOT)
    rows = session.rows.read_all()
    tokens = np.asarray(session.tokens)[rows]
    times = np.asarray(session.times)[rows]
    decisions = times[[7, 20, 20, len(rows) - 1]] + 1
    messages = DayMessages(settings, "2025-02-03", decisions, True, PROJECT_ROOT)
    columns = [FIELD_COLUMNS[name] for name in list_input_fields("NQ")]
    for is_mirrored, expected in [(0, tokens), (1, mirror_tokens(tokens, VOCABULARY))]:
        found = messages.read(np.arange(4), is_mirrored)
        for place, last in enumerate([7, 20, 20, len(rows) - 1]):
            assert np.array_equal(found[place], expected[last - 7:last + 1][:, columns])
    with pytest.raises(ValueError):
        DayMessages(settings, "2025-02-03", decisions, False, PROJECT_ROOT).read(np.arange(4), 1)
