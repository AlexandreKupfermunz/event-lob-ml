"""Tests of the same-day test without PyTorch: slots, plans, blocks, choice of the settings."""

import datetime
import pathlib

import numpy as np
import pytest
import yaml

from src.continual.same_day_plan import (CONTINUOUS, NIGHTLY, TODAY, YESTERDAY, Learn, Measure, choose_settings,
                                         count_slots, find_slot, list_measured_days, list_measured_slots, plan_day,
                                         plan_measure_week, plan_settings_week, plan_week, slot_bounds)
from src.continual.setting_choice import Setting
from src.continual.slot_blocks import count_whole_blocks, draw_slot_blocks, list_slot_blocks
from src.eda.day_windows import to_utc_ns
from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES, NONE_ID
from src.tokenizer.vocabulary import load_vocabulary
from src.training import stream_rows
from src.training.stream_rows import StreamRows

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((PROJECT_ROOT / "configs/continual/same_day.yaml").read_text(encoding="utf-8"))
SETTING = Setting(0.0001, 1)


def test_slots_follow_new_york_time():
    """Slot 31 starts at 09:30, and a session has 46 slots."""
    day = "2026-06-09"
    assert find_slot("18:00", 30) == 0
    assert list_measured_slots(CONFIG) == list(range(31, 44))
    assert slot_bounds(day, 31, 30)[0] == to_utc_ns(datetime.date(2026, 6, 9), "09:30")
    assert slot_bounds(day, 43, 30)[1] == to_utc_ns(datetime.date(2026, 6, 9), "16:00")
    assert count_slots(day, 30) == 46
    with pytest.raises(ValueError):
        find_slot("09:45", 30)


@pytest.mark.parametrize("version", [TODAY, YESTERDAY])
def test_a_slot_is_learned_only_after_its_measure(version):
    """Before the measure of slot s: exactly the slots 0 to s - 1 of the right day."""
    plan = plan_day(CONFIG, version, SETTING, "2026-06-08", "2026-06-09")
    expected_day = {TODAY: "2026-06-09", YESTERDAY: "2026-06-08"}[version]
    learned = []
    measured = []
    for action in plan.actions:
        if isinstance(action, Learn):
            assert action.day == expected_day
            assert {action.day, action.paired_day} == {"2026-06-08", "2026-06-09"}
            learned.append(action.slot)
        else:
            assert action.day == "2026-06-09"
            assert learned == list(range(action.slot))
            measured.append(action.slot)
    assert measured == list_measured_slots(CONFIG)


def test_the_week_learns_every_past_slot_once():
    """Continuous knows all the past. Nightly knows all the days before, and nothing of its own day."""
    plan = plan_week(CONFIG, SETTING, "2026-06-07")
    learned = []
    counts = {NIGHTLY: 0, CONTINUOUS: 0}
    for action in plan.actions:
        if isinstance(action, Learn):
            learned.append((action.day, action.slot))
            continue
        before = [(day, slot) for day in ["2026-06-08", "2026-06-09", "2026-06-10", "2026-06-11", "2026-06-12"]
                  for slot in range(46) if day < action.day]
        if action.version == CONTINUOUS:
            before += [(action.day, slot) for slot in range(action.slot)]
        assert learned == before
        counts[action.version] += 1
    assert counts == {NIGHTLY: 52, CONTINUOUS: 52}


def test_the_measure_week_is_not_in_the_tries():
    """The settings week and the measure week share no day."""
    tried = {action.day for plan in plan_settings_week(CONFIG) for action in plan.actions}
    plans = plan_measure_week(CONFIG, {TODAY: SETTING, YESTERDAY: SETTING})
    measured = {action.day for group in plans.values() for plan in group for action in plan.actions}
    assert len(tried) == 5 and len(measured) == 5
    assert tried.isdisjoint(measured)
    assert len(plan_settings_week(CONFIG)) == 2 * 4 * 4
    assert [day for _, day in list_measured_days("2026-06-07")][0] == "2026-06-09"


def test_each_message_of_a_slot_is_measured_once():
    """With at least half a context of past, also when the slot is shorter than a block."""
    context = 8
    for first, end in [(100, 101), (100, 103), (100, 108), (100, 131), (1, 30), (5, 9)]:
        scored = []
        for block in list_slot_blocks(first, end, context):
            assert block.start >= 0
            assert block.start + context <= end - 1
            if block.start > 0:
                assert block.first_scored >= context // 2
            scored += range(block.start + block.first_scored + 1, block.start + context + 1)
        assert scored == list(range(first, end))
    assert list_slot_blocks(50, 50, context) == []


def test_learned_blocks_stay_inside_the_slot():
    """Every draw gives the number of blocks that was promised, and no block is read twice."""
    context = 16
    for message_count in [0, 16, 17, 32, 33, 100, 1000]:
        block_count = count_whole_blocks(message_count, context)
        for seed in range(30):
            starts = np.sort(draw_slot_blocks(500, 500 + message_count, context, block_count, [seed]))
            assert len(starts) == block_count
            if block_count > 0:
                assert starts[0] >= 500
                assert starts[-1] + context + 1 <= 500 + message_count
                assert (np.diff(starts) >= context).all()


def test_count_before_a_row(monkeypatch):
    """Same as counting all the messages before the row."""
    monkeypatch.setattr(stream_rows, "MARK_SPACING", 16)
    vocabulary = load_vocabulary(PROJECT_ROOT / "configs/tokenizer/vocabulary_v2.json")
    tokens = np.full((900, len(FIELD_NAMES)), NONE_ID, dtype=np.uint8)
    tokens[1:, FIELD_COLUMNS["market"]] = np.random.default_rng(1).integers(2, 4, 899)
    rows = StreamRows(tokens, vocabulary, "NQ")
    places = rows.read_all()
    for row in range(901):
        assert rows.count_before(row) == int((places < row).sum())


def test_each_version_keeps_its_lowest_loss():
    """No other rule: a very small difference is enough."""
    losses = {(TODAY, 0.0001, 1): 6.001, (TODAY, 0.0003, 1): 6.0, (TODAY, 0.0001, 2): 6.1, (TODAY, 0.0003, 2): 6.2,
              (YESTERDAY, 0.0001, 1): 6.3, (YESTERDAY, 0.0003, 1): 6.4, (YESTERDAY, 0.0001, 2): 6.2,
              (YESTERDAY, 0.0003, 2): 6.5}

    def read_bits(plans, version):
        assert len(plans) == 4
        return losses[(version, plans[0].setting.learning_rate, plans[0].setting.passes)]

    assert choose_settings(CONFIG, read_bits) == {TODAY: Setting(0.0003, 1), YESTERDAY: Setting(0.0001, 2)}
    assert isinstance(plan_settings_week(CONFIG)[0].actions[-1], Measure)
