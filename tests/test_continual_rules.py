"""Tests of phase 10 without PyTorch: blocks of each method, choice of the settings."""

import numpy as np
import pytest

from src.continual.setting_choice import Setting, choose_setting, list_settings
from src.continual.update_blocks import CONTROL, NAIVE, REPLAY, RETRAINED, draw_update_blocks
from src.training.blocks import draw_training_blocks

COUNTS = [5000, 4000, 2000]              # two old days, then the new day
CONTEXT = 10


def as_pairs(blocks):
    """Set of (day, start)."""
    return set(map(tuple, blocks.tolist()))


def test_each_method_reads_the_right_days():
    """Naive: new day only. Control: old days only, same number of blocks. Replay: one half of each."""
    naive = draw_update_blocks(NAIVE, COUNTS, CONTEXT, 1, 0)
    control = draw_update_blocks(CONTROL, COUNTS, CONTEXT, 1, 0)
    replay = draw_update_blocks(REPLAY, COUNTS, CONTEXT, 1, 0)
    assert (naive[:, 0] == 2).all()
    assert (control[:, 0] < 2).all()
    assert set(control[:, 0]) == {0, 1}
    assert len(control) == len(naive)
    assert len(replay) == 2 * len(naive)
    assert (replay[:, 0] == 2).sum() == len(naive)
    assert as_pairs(replay) == as_pairs(naive) | as_pairs(control)
    # Shuffled: the new blocks are not all at the start.
    assert 0.3 < np.mean(replay[:len(naive), 0] == 2) < 0.7


def test_no_block_twice_and_none_after_the_end():
    """In one pass."""
    for method in [NAIVE, REPLAY, CONTROL, RETRAINED]:
        blocks = draw_update_blocks(method, COUNTS, CONTEXT, 1, 0)
        assert len(as_pairs(blocks)) == len(blocks)
        for day, start in blocks:
            assert start + CONTEXT + 1 <= COUNTS[day]


def test_the_draw_depends_on_the_seed_and_the_pass():
    """Same seed and pass = same blocks. The old blocks change at each pass."""
    first = draw_update_blocks(REPLAY, COUNTS, CONTEXT, 1, 0)
    assert np.array_equal(first, draw_update_blocks(REPLAY, COUNTS, CONTEXT, 1, 0))
    assert as_pairs(first) != as_pairs(draw_update_blocks(REPLAY, COUNTS, CONTEXT, 1, 1))
    assert as_pairs(first) != as_pairs(draw_update_blocks(REPLAY, COUNTS, CONTEXT, 2, 0))


def test_the_retraining_reads_like_phase_8():
    """Exactly the blocks of the pre-training."""
    assert np.array_equal(draw_update_blocks(RETRAINED, COUNTS, CONTEXT, 1, 3),
                          draw_training_blocks(COUNTS, CONTEXT, 1, 3))


def test_too_few_old_blocks():
    """Refused, and not silently shorter."""
    with pytest.raises(ValueError):
        draw_update_blocks(REPLAY, [100, 2000], CONTEXT, 1, 0)


def test_the_cheapest_of_the_equal_settings_is_kept():
    """Fewer passes first, then the lower learning rate."""
    settings = list_settings({"learning_rates": [0.0003, 0.0001], "passes": [2, 1]})
    assert settings == [Setting(0.0001, 1), Setting(0.0003, 1), Setting(0.0001, 2), Setting(0.0003, 2)]
    assert choose_setting(settings, [5.910, 5.904, 5.903, 5.900], 0.005) == Setting(0.0003, 1)
    assert choose_setting(settings, [5.910, 5.906, 5.907, 5.900], 0.005) == Setting(0.0003, 2)
