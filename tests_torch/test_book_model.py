"""Tests of the transformer that reads the 10 levels of the book."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.evaluation.book_pretraining_report import build_report, judge_book  # noqa: E402
from src.tokenizer.book_file import COLUMN_COUNT, build_paths  # noqa: E402
from src.tokenizer.fields import FIELD_NAMES  # noqa: E402
from src.training.complete_validation import measure_complete_days, read_complete_days  # noqa: E402
from src.training.memory_check import learn_by_heart  # noqa: E402
from src.training.pretraining_run import MessageSession, Pretraining, build_model  # noqa: E402
from src.training.sequences import cut_sequences, split_questions  # noqa: E402
from tests_torch.test_pretraining import (DAYS, PROJECT_ROOT, VOCABULARY, add_week_settings, config,  # noqa: E402, F401
                                          write_random_session)

TINY = {"name": "tiny", "width": 16, "layers": 1, "heads": 2}


def write_random_book(folder, day, token_count, seed):
    """Another book for each token."""
    generator = np.random.default_rng(seed)
    folder.mkdir(exist_ok=True)
    paths = build_paths(folder, day)
    np.save(paths["states"], generator.integers(0, 256, (token_count, COLUMN_COUNT), dtype=np.uint8))
    np.save(paths["rows"], np.arange(token_count, dtype=np.int32))
    paths["metadata"].write_text(json.dumps({"market": "NQ", "token_count": token_count}))


@pytest.fixture
def book_config(config, tmp_path):  # noqa: F811
    """The small training, with random books."""
    for seed, day in enumerate(DAYS):
        write_random_book(tmp_path / "books", day, 700, seed)
    return dict(config, books_dir=str(tmp_path / "books"), checkpoint_dir=str(tmp_path / "with_book"))


def read_inputs(settings, start=5):
    """One sequence of the first day."""
    session = MessageSession(settings, DAYS[0], PROJECT_ROOT)
    sequences = cut_sequences(session.tokens, session.rows, np.array([start]), settings["context"], session.book)
    return session, sequences, split_questions(sequences, "NQ", "cpu")


def test_the_book_follows_its_message(book_config):
    """The columns of the book are those of the same token, and they are not in the answers."""
    session, sequences, (inputs, targets) = read_inputs(book_config)
    rows = session.rows.read(5, book_config["context"] + 1)
    states = np.load(build_paths(book_config["books_dir"], DAYS[0])["states"])
    assert np.array_equal(sequences[0, :, :len(FIELD_NAMES)], session.tokens[rows])
    assert np.array_equal(sequences[0, :, len(FIELD_NAMES):], states[rows])
    assert inputs.shape[2] == 16 + COLUMN_COUNT
    assert np.array_equal(inputs[0, :, 16:].numpy(), states[rows[:-1]])
    assert targets.shape[2] == 6


def test_the_other_weights_start_with_the_same_values(config, book_config):  # noqa: F811
    """Same seed: the only new weights are those of the network of the book."""
    without = build_model(config, TINY, VOCABULARY).state_dict()
    with_book = build_model(book_config, TINY, VOCABULARY).state_dict()
    assert all(torch.equal(weights, with_book[name]) for name, weights in without.items())
    assert {name.split(".")[0] for name in with_book if name not in without} == {"book_network"}


def test_the_model_reads_the_book_but_not_the_future(book_config):
    """Another book at message 8 changes the losses from this place on, and none before."""
    _, _, (inputs, targets) = read_inputs(book_config)
    model = build_model(book_config, TINY, VOCABULARY)
    changed = inputs.clone()
    changed[:, 8, 16:] = 255 - changed[:, 8, 16:]
    with torch.no_grad():
        difference = (model(inputs, targets) - model(changed, targets)).abs().sum(dim=2)[0]
    assert (difference[:8] == 0).all()
    assert (difference[8:] > 0).all()


def test_missing_columns_are_refused(config, book_config):  # noqa: F811
    """A model with the book never runs without it, and the opposite."""
    _, _, with_book = read_inputs(book_config)
    _, _, without = read_inputs(config)
    with pytest.raises(ValueError):
        build_model(config, TINY, VOCABULARY)(*with_book)
    with pytest.raises(ValueError):
        build_model(book_config, TINY, VOCABULARY)(*without)


def test_training_with_the_book_and_report(config, book_config):  # noqa: F811
    """The two trainings go to the end, are measured on the same messages, and are compared."""
    tables = []
    for settings in [config, book_config]:
        add_week_settings(settings)
        training = Pretraining(settings, "tiny", PROJECT_ROOT, "cpu")
        training.run()
        measure_complete_days(settings, "tiny", PROJECT_ROOT, "cpu")
        tables.append(read_complete_days(settings, "tiny", PROJECT_ROOT))
    report_config = dict(book_config, book_choice={"smallest_gain_bits": 0.05})
    report = build_report(report_config, tables[1], tables[0], training.history)
    assert "nan" not in report
    assert judge_book(tables[1], tables[1], 0.05)[0] is False
    with pytest.raises(ValueError):
        build_report(report_config, tables[1], {DAYS[1]: tables[0][DAYS[1]]}, training.history)


def test_learning_by_heart_with_the_book(book_config):
    """The check that runs before the long training."""
    book_config["memory_check"] = {"sequences": 2, "context": 8, "steps": 150, "learning_rate": 0.01}
    book_config["training"] = [DAYS[0]]
    losses = learn_by_heart(book_config, TINY, "cpu", "float32", PROJECT_ROOT)
    assert losses[-1] < losses[0] / 3
