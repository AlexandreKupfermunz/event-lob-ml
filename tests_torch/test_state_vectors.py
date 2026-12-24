"""Tests of the state vectors: which messages are read, and going on after a stop."""

import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.training.pretraining_run import build_model  # noqa: E402
from src.training.state_vectors import compute_vectors, find_last_messages  # noqa: E402
from src.tokenizer.vocabulary import load_vocabulary  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
VOCABULARY = load_vocabulary(PROJECT_ROOT / "configs" / "tokenizer" / "vocabulary_v1.json")
SETTINGS = {"seed": 1, "stream": "NQ", "context": 8, "chained_heads": True, "sequences_per_step": 3,
            "precision": "float32"}
SIZE = {"name": "tiny", "width": 16, "layers": 2, "heads": 2}


def build_tiny_case():
    """A small model and 60 random messages."""
    model = build_model(SETTINGS, SIZE, VOCABULARY).eval()
    generator = np.random.default_rng(1)
    columns = [generator.integers(0, table.num_embeddings, 60) for table in model.input_tables]
    return model, np.stack(columns, axis=1).astype(np.uint8)


def test_last_message_of_a_decision():
    """A message received exactly at the decision is known. A later one is not."""
    times = np.array([0, 10, 20, 20, 30])
    assert find_last_messages(times, np.array([19, 20, 29, 30, 99]), 2).tolist() == [1, 3, 3, 4, 4]
    with pytest.raises(ValueError):
        find_last_messages(times, np.array([5]), 2)


def test_only_the_context_is_read():
    """Erasing the future or the messages older than the context changes nothing."""
    model, messages = build_tiny_case()
    last = np.array([20, 40, 40, 33, 59])
    vectors = compute_vectors(model, messages, last, SETTINGS, "cpu")
    assert vectors.shape == (5, 16)
    assert np.array_equal(vectors[1], vectors[2])
    erased = np.zeros_like(messages)
    erased[33:41] = messages[33:41]
    again = compute_vectors(model, erased, np.array([40]), SETTINGS, "cpu")
    np.testing.assert_allclose(again[0], vectors[1], atol=1e-6)
    erased[33] = 0
    assert np.abs(compute_vectors(model, erased, np.array([40]), SETTINGS, "cpu")[0] - vectors[1]).max() > 1e-4


def test_the_vector_is_the_state_that_predicts_the_next_message():
    """Same state as in the pre-training, at the last place of the sequence."""
    model, messages = build_tiny_case()
    inputs = torch.from_numpy(messages[33:41].astype(np.int32)).unsqueeze(0)
    with torch.no_grad():
        state = model.read_messages(inputs)[0, -1].numpy()
    np.testing.assert_allclose(compute_vectors(model, messages, np.array([40]), SETTINGS, "cpu")[0], state, atol=1e-6)
