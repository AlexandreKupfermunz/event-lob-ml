"""Tests of the transformer and of the sequences: no message sees the future, no head sees its answer."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.event_transformer import EventTransformer, ModelSettings  # noqa: E402
from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES  # noqa: E402
from src.training.sequences import cut_sequences, split_questions  # noqa: E402
from src.training.stream_rows import StreamRows  # noqa: E402
from tests_torch.test_pretraining import VOCABULARY  # noqa: E402
from src.training.stream_fields import MERGED, list_input_fields, list_target_fields  # noqa: E402

INPUT_SIZES = {"action": 6, "side": 4, "spread": 5}
TARGET_SIZES = {"action": 6, "side": 4, "size": 5}
LENGTH = 12


def build_model(chained_heads):
    """A very small model."""
    torch.manual_seed(1)
    settings = ModelSettings(width=16, layer_count=2, head_count=2, context_length=LENGTH,
                             chained_heads=chained_heads)
    return EventTransformer(settings, INPUT_SIZES, TARGET_SIZES)


def draw_questions(sequence_count=3):
    """Random inputs and targets."""
    generator = torch.Generator().manual_seed(2)
    inputs = [torch.randint(0, size, (sequence_count, LENGTH), generator=generator) for size in INPUT_SIZES.values()]
    targets = [torch.randint(0, size, (sequence_count, LENGTH), generator=generator)
               for size in TARGET_SIZES.values()]
    return torch.stack(inputs, dim=2), torch.stack(targets, dim=2)


@pytest.mark.parametrize("chained_heads", [False, True])
def test_a_later_message_changes_nothing_before(chained_heads):
    """The losses before the changed message are the same. The ones after are not."""
    model = build_model(chained_heads)
    inputs, targets = draw_questions()
    changed = inputs.clone()
    changed[:, 7] = (changed[:, 7] + 1) % 4
    with torch.no_grad():
        losses = model(inputs, targets)
        changed_losses = model(changed, targets)
    assert torch.allclose(losses[:, :7], changed_losses[:, :7], atol=1e-6)
    assert not torch.allclose(losses[:, 7:], changed_losses[:, 7:], atol=1e-6)


@pytest.mark.parametrize("chained_heads", [False, True])
@pytest.mark.parametrize("field", [0, 1, 2])
def test_a_head_reads_only_the_earlier_fields(chained_heads, field):
    """Changing the answer of a field must not change the scores of this field or of an earlier one."""
    model = build_model(chained_heads)
    inputs, targets = draw_questions()
    changed = targets.clone()
    changed[:, :, field] = (changed[:, :, field] + 1) % list(TARGET_SIZES.values())[field]
    with torch.no_grad():
        states = model.read_messages(inputs)
        scores = model.score_fields(states, targets)
        changed_scores = model.score_fields(states, changed)
    for other in range(len(TARGET_SIZES)):
        is_same = torch.allclose(scores[other], changed_scores[other], atol=1e-6)
        assert is_same == (not chained_heads or other <= field)


def test_a_new_model_knows_nothing():
    """With small random weights, the loss is about log(number of values)."""
    inputs, targets = draw_questions(50)
    with torch.no_grad():
        means = build_model(True)(inputs, targets).mean(dim=(0, 1))
    for mean, size in zip(means.tolist(), TARGET_SIZES.values()):
        assert mean == pytest.approx(math.log(size), abs=0.05)


def test_the_model_can_learn_by_heart():
    """Two short sequences: the loss must become almost 0. If not, the training is broken."""
    model = build_model(True)
    inputs, targets = draw_questions(2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
    for _ in range(300):
        optimizer.zero_grad()
        loss = model(inputs, targets).sum(dim=2).mean()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05


def test_targets_are_one_message_later():
    """Question t reads message t and must find message t + 1."""
    tokens = np.zeros((10, len(FIELD_NAMES)), dtype=np.uint8)
    tokens[:, FIELD_COLUMNS["action"]] = np.arange(10)
    tokens[:, FIELD_COLUMNS["market"]] = VOCABULARY.category_id("market", "NQ")
    tokens[[2, 5, 8], FIELD_COLUMNS["market"]] = VOCABULARY.category_id("market", "ES")
    rows = StreamRows(tokens, VOCABULARY, "NQ")                   # rows 0, 1, 3, 4, 6, 7 and 9
    sequences = cut_sequences(tokens, rows, np.array([0, 2]), 4)
    inputs, targets = split_questions(sequences, "NQ", "cpu")
    input_column = list_input_fields("NQ").index("action")
    target_column = list_target_fields("NQ").index("action")
    assert inputs[:, :, input_column].tolist() == [[0, 1, 3, 4], [3, 4, 6, 7]]
    assert targets[:, :, target_column].tolist() == [[1, 3, 4, 6], [4, 6, 7, 9]]
    assert split_questions(sequences, MERGED, "cpu")[1].shape == (2, 4, 7)


def test_a_sequence_stays_in_the_session():
    """The last start allowed uses the last message."""
    tokens = np.zeros((10, len(FIELD_NAMES)), dtype=np.uint8)
    rows = StreamRows(tokens, VOCABULARY, MERGED)
    assert cut_sequences(tokens, rows, np.array([5]), 4).shape == (1, 5, len(FIELD_NAMES))
    with pytest.raises(ValueError):
        cut_sequences(tokens, rows, np.array([6]), 4)
