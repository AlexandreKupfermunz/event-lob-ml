"""Tests of what makes 9 weeks possible: marks instead of all the rows, and fewer training decisions."""

import pathlib

import numpy as np
import pytest
import yaml

from src.calendars.weeks import expand_training_weeks
from src.evaluation.week_pretraining_report import choose_passes
from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES, NONE_ID
from src.tokenizer.vocabulary import load_vocabulary
from src.training import baseline_run, stream_rows
from src.training.decision_rows import DecisionRows, keep_training_decisions
from src.training.probing_run import load_classes
from src.training.stream_fields import MERGED, find_stream_rows
from src.training.stream_rows import StreamRows

SECOND = 1_000_000_000
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
VOCABULARY = load_vocabulary(PROJECT_ROOT / "configs/tokenizer/vocabulary_v1.json")


def load_yaml(name):
    """Reads a YAML file of configs/."""
    return yaml.safe_load((PROJECT_ROOT / "configs" / name).read_text(encoding="utf-8"))


def make_tokens(count, seed):
    """Random markets. Long parts have ES only, so some marks are far from each other."""
    generator = np.random.default_rng(seed)
    tokens = np.full((count, len(FIELD_NAMES)), NONE_ID, dtype=np.uint8)
    markets = generator.integers(2, 4, count - 1)
    markets[count // 3:count // 2] = VOCABULARY.category_id("market", "ES")
    tokens[1:, FIELD_COLUMNS["market"]] = markets
    return tokens


@pytest.mark.parametrize("stream_name", ["NQ", "ES", MERGED])
@pytest.mark.parametrize("count", [2, 63, 64, 65, 5000])
def test_marks_give_the_same_rows(stream_name, count, monkeypatch):
    """Every start, small and large parts, with marks and file parts that do not fall at the same place."""
    monkeypatch.setattr(stream_rows, "MARK_SPACING", 16)
    monkeypatch.setattr(stream_rows, "CHUNK_ROWS", 37)
    tokens = make_tokens(count, count)
    expected = find_stream_rows(tokens, VOCABULARY, stream_name)
    rows = StreamRows(tokens, VOCABULARY, stream_name)
    assert len(rows) == len(expected)
    assert len(rows.marks) == (len(expected) + 15) // 16
    assert np.array_equal(rows.read_all(), expected)
    for length in [1, 15, 16, 17, 40]:
        for start in range(0, len(expected) - length + 1, 1 + len(expected) // 200):
            assert np.array_equal(rows.read(start, length), expected[start:start + length])
        if len(expected) >= length:
            assert np.array_equal(rows.read(len(expected) - length, length), expected[-length:])
    with pytest.raises(ValueError):
        rows.read(len(expected), 1)


def test_one_training_decision_every_5_seconds():
    """On round times. With 1 second, everything is kept."""
    times = (1_000_000 + np.arange(12)) * SECOND
    assert np.flatnonzero(keep_training_decisions(times, 5)).tolist() == [0, 5, 10]
    assert keep_training_decisions(times, 1).all()


def test_only_the_training_loses_decisions(monkeypatch):
    """Without the setting, nothing changes: phases 6 and 9 are found again."""
    times = (1_000_000 + np.arange(20)) * SECOND
    rows = DecisionRows(times, {"spread": np.arange(20)}, {"label": np.arange(20)})
    monkeypatch.setattr(baseline_run, "load_round_rows", lambda *arguments: rows)
    config = {"decision_interval_seconds": 1}
    assert baseline_run.load_training_rows(config, {}, "day", 10, None) is rows
    config["seconds_between_training_decisions"] = 5
    kept = baseline_run.load_training_rows(config, {}, "day", 10, None)
    assert kept.features["spread"].tolist() == kept.outcomes["label"].tolist() == [0, 5, 10, 15]


def test_the_placebo_moves_the_same_time():
    """Labels moved by 10 seconds: 10 places with one decision per second, 2 places with one every 5 seconds."""
    labels = np.array([-1, 0, 1, 0, 1, -1])
    rows = DecisionRows(np.arange(6), {}, {"label": labels})
    assert load_classes(rows, 5, 10).tolist() == np.roll(labels + 1, -2).tolist()


def test_the_long_trainings_differ_only_by_the_passes():
    """And they read the training and validation weeks of the plan, never the final test."""
    short = load_yaml("training/weeks_nq_2passes.yaml")
    long = load_yaml("training/weeks_nq_4passes.yaml")
    different = {name for name in short if short[name] != long[name]}
    assert different == {"checkpoint_dir", "most_passes", "patience_passes"} and set(short) == set(long)
    weeks = load_yaml("weeks.yaml")["weeks"]
    for role, field in [("training", "training_weeks"), ("validation", "validation_weeks")]:
        assert short[field] == [week["sunday"] for week in weeks if week["role"] == role]
    expanded = expand_training_weeks(short)
    assert len(expanded["training"]) == 45 and len(expanded["validation_days"]) == 10
    old = load_yaml("training/pretraining.yaml")
    for name in ["context", "sequences_per_step", "learning_rate", "warm_up_steps", "weight_decay", "seed"]:
        assert short[name] == old[name]


def test_choice_of_the_passes():
    """The limit of the journal: 0.05 bit."""
    config = load_yaml("training/weeks_nq_2passes.yaml")
    assert choose_passes(config, 5.80, 5.74)[0] == 4
    assert choose_passes(config, 5.80, 5.76)[0] == 2
