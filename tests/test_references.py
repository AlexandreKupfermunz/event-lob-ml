"""Tests of the simple references of phase 8 and of the loss table, on small tokens made by hand."""

import pathlib

import numpy as np
import pytest

from src.evaluation.token_loss import EVERY_MESSAGE, FIRST_OF_EVENT, LossTable, find_event_starts
from src.models.count_tables import NOW, PREVIOUS, CountModel, CountTable
from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES, NONE_ID, SESSION_START
from src.tokenizer.vocabulary import load_vocabulary
from src.training.reference_run import read_key
from src.training.stream_fields import (MARKET_TIME_FIELD, MERGED, MERGED_TIME_FIELD, find_stream_rows,
                                        list_input_fields, list_target_fields)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
VOCABULARY = load_vocabulary(PROJECT_ROOT / "configs" / "tokenizer" / "vocabulary_v1.json")
STRENGTH = 20


def build_tokens(messages):
    """messages: list of (market, action, is_last). The first token is [SESSION_START]."""
    tokens = np.full((len(messages) + 1, len(FIELD_NAMES)), NONE_ID, dtype=np.uint8)
    tokens[0, FIELD_COLUMNS["action"]] = VOCABULARY.category_id("action", SESSION_START)
    for row, (market, action, is_last) in enumerate(messages, start=1):
        tokens[row, FIELD_COLUMNS["market"]] = VOCABULARY.category_id("market", market)
        tokens[row, FIELD_COLUMNS["action"]] = VOCABULARY.category_id("action", action)
        tokens[row, FIELD_COLUMNS["is_last_in_event"]] = VOCABULARY.category_id("is_last_in_event", is_last)
    return tokens


def test_a_stream_never_has_both_times():
    """NQ alone must not see the time since an ES message, and the merged stream only uses the merged time."""
    for stream_name in ["NQ", "ES"]:
        assert MARKET_TIME_FIELD in list_input_fields(stream_name)
        assert MERGED_TIME_FIELD not in list_input_fields(stream_name)
        assert "market" not in list_target_fields(stream_name)
    assert MERGED_TIME_FIELD in list_input_fields(MERGED)
    assert MARKET_TIME_FIELD not in list_input_fields(MERGED)
    assert list_target_fields(MERGED)[0] == "market"


def test_details_and_context_are_read_but_not_predicted():
    """The book after the message would give the answer: it is never a target."""
    for stream_name in ["NQ", MERGED]:
        assert "spread" in list_input_fields(stream_name)
        assert "spread" not in list_target_fields(stream_name)
        assert "is_last_in_event" not in list_target_fields(stream_name)


def test_one_market_keeps_only_its_rows():
    """The stream of NQ has the start of the session and the NQ rows."""
    tokens = build_tokens([("NQ", "A", "yes"), ("ES", "A", "yes"), ("NQ", "C", "yes")])
    assert find_stream_rows(tokens, VOCABULARY, "NQ").tolist() == [0, 1, 3]
    assert find_stream_rows(tokens, VOCABULARY, MERGED).tolist() == [0, 1, 2, 3]


def test_an_event_cut_by_the_other_market_has_one_start():
    """NQ: T, F, C is one event, even with an ES message in the middle."""
    tokens = build_tokens([("NQ", "T", "no"), ("ES", "A", "yes"), ("NQ", "F", "no"), ("NQ", "C", "yes"),
                           ("NQ", "A", "yes"), ("ES", "C", "yes")])
    assert find_event_starts(tokens, VOCABULARY).tolist() == [False, True, True, False, False, True, True]


def test_two_levels_are_mixed_by_hand():
    """After an A: 3 C and 1 A. After a C: 2 A. The rare situation goes towards the general level."""
    tokens = build_tokens([("NQ", action, "yes") for action in "ACACACA"] + [("NQ", "A", "yes")])
    previous = tokens[1:-1]
    now = tokens[2:]
    levels = {"action": [[], [(PREVIOUS, "action")]]}
    model = CountModel(levels, VOCABULARY, STRENGTH)
    model.add(previous, now)
    model.finish()
    uniform = 1 / VOCABULARY.id_count("action")
    general = (3 + STRENGTH * uniform) / (7 + STRENGTH)            # 3 C out of 7 messages
    precise = (3 + STRENGTH * general) / (4 + STRENGTH)            # 3 C out of 4 messages after an A
    assert model.message_bits(previous, now)[0, 0] == pytest.approx(-np.log2(precise))


def test_probabilities_add_up_to_one():
    """Even for a situation never seen."""
    generator = np.random.default_rng(1)
    tokens = np.full((500, len(FIELD_NAMES)), NONE_ID, dtype=np.uint8)
    for field in ["action", "distance"]:
        tokens[:, FIELD_COLUMNS[field]] = generator.integers(1, 8, len(tokens))
    model = CountModel({"action": [[]], "distance": [[], [(NOW, "action"), (PREVIOUS, "distance")]]},
                       VOCABULARY, STRENGTH)
    model.add(tokens[:-1], tokens[1:])
    model.finish()
    for action in [3, 10]:
        value_count = VOCABULARY.id_count("distance")
        previous = np.repeat(tokens[:1], value_count, axis=0)
        now = previous.copy()
        now[:, FIELD_COLUMNS["action"]] = action
        now[:, FIELD_COLUMNS["distance"]] = np.arange(value_count)
        probabilities = 2.0 ** -model.message_bits(previous, now)[:, 1]
        assert probabilities.sum() == pytest.approx(1.0)


def test_a_field_cannot_read_a_later_field():
    """The action is predicted first: it cannot read the distance of the same message."""
    with pytest.raises(ValueError):
        CountModel({"action": [[(NOW, "distance")]], "distance": [[]]}, VOCABULARY, STRENGTH)
    with pytest.raises(ValueError):
        CountModel({"action": [[(NOW, "action")]]}, VOCABULARY, STRENGTH)


def test_a_table_too_large_is_refused():
    """Protects the memory of the machine."""
    fields = ["distance", "new_distance", "order_age_ns", "size", "gap_ns"]
    keys = [(PREVIOUS, field) for field in fields]
    with pytest.raises(ValueError):
        CountTable("distance", keys, VOCABULARY)


def test_the_time_key_depends_on_the_stream():
    """`time` is the time of the market alone, or of the merged stream."""
    assert read_key("previous.time", "NQ") == (PREVIOUS, MARKET_TIME_FIELD)
    assert read_key("now.time", MERGED) == (NOW, MERGED_TIME_FIELD)
    with pytest.raises(ValueError):
        read_key("next.time", MERGED)


def test_loss_table_means():
    """Means by market, by window and for the first messages of the events."""
    table = LossTable(["market", "action"], ["NQ", "ES"], ["night", "day"])
    bits = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    markets = np.array([0, 0, 1, 0])
    windows = np.array([0, 1, 1, -1])
    table.add(bits, markets, windows, np.array([True, False, True, True]))
    assert table.message_count() == 4
    assert table.total() == pytest.approx(9.0)
    assert table.total(["action"], market_name="NQ") == pytest.approx(14 / 3)
    assert table.field_means(market_name="NQ", messages=FIRST_OF_EVENT).tolist() == [4.0, 5.0]
    assert table.field_means(window_name="day", messages=EVERY_MESSAGE).tolist() == [4.0, 5.0]
    assert np.isnan(table.field_means(market_name="ES", window_name="night")).all()
