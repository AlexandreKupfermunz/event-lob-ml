"""Tests of the price steps: cutting of the path, and cases of the words."""

import numpy as np
import pytest

from src.eda.quotes import Quotes
from src.labels.price_path import PricePath
from src.labels.price_steps import LINES_TO_BARRIER, find_steps
from src.tokenizer.step_words import TIME_CASES, StepWords, read_words, write_words

SECOND = 1_000_000_000


@pytest.fixture
def path():
    """A random price that jumps, sometimes over several lines."""
    generator = np.random.default_rng(1)
    times = np.cumsum(generator.integers(1, SECOND // 2, 20_000))
    mids = 86_000 + np.cumsum(generator.choice([-3.0, -0.5, 0.5, 3.0], 20_000, p=[0.05, 0.45, 0.45, 0.05]))
    return PricePath(Quotes(times, mids - 1, mids + 1, np.ones(len(times), dtype=bool)))


def walk(path, time_ns, mid, barrier, horizon_seconds):
    """The steps of one decision, price after price."""
    line = 0
    last_ns = time_ns
    end_ns = time_ns + horizon_seconds * SECOND
    found = []
    for touch_ns, price in zip(path.ts_ns, path.mid):
        if touch_ns <= time_ns:
            continue
        if touch_ns > end_ns or abs(line) == LINES_TO_BARRIER:
            break
        place = (price - mid) * LINES_TO_BARRIER / barrier
        while abs(line) < LINES_TO_BARRIER and abs(place - line) >= 1:
            move = int(np.sign(place - line))
            line = line + move
            found.append((move == 1, (touch_ns - last_ns) / max(end_ns - last_ns, 1), move * (place - line)))
            last_ns = touch_ns
    return found, line


def test_the_steps_are_those_of_a_plain_walk(path):
    """Direction, time and overshoot of every step, and the labels."""
    times = path.ts_ns[100] + np.arange(60) * 31 * SECOND
    mids = path.mid_at(times)
    barriers = np.random.default_rng(2).choice([4.0, 6.5, 12.0], len(times))
    steps = find_steps(path, times, mids, barriers, 30)
    ends = np.cumsum(steps.counts)
    lines = steps.last_lines()
    for place in range(len(times)):
        found, line = walk(path, times[place], mids[place], barriers[place], 30)
        chosen = slice(ends[place] - steps.counts[place], ends[place])
        assert len(found) == steps.counts[place] and line == lines[place]
        if len(found) > 0:
            directions, shares, overshoots = zip(*found)
            assert steps.is_up[chosen].tolist() == list(directions)
            np.testing.assert_allclose(steps.time_shares[chosen], shares, atol=1e-6)
            np.testing.assert_allclose(steps.overshoots[chosen], overshoots, atol=1e-6)
    assert set(np.unique(steps.labels())) == {-1, 0, 1}


def test_a_later_price_changes_no_finished_step(path):
    """The steps read nothing after the horizon."""
    times = path.ts_ns[100] + np.arange(5) * 31 * SECOND
    mids = path.mid_at(times)
    first = find_steps(path, times, mids, np.full(5, 6.0), 30)
    changed = np.where(path.ts_ns > times[-1] + 30 * SECOND, path.mid + 50, path.mid)
    other = PricePath(Quotes(path.ts_ns, changed - 1, changed + 1, np.ones(len(changed), dtype=bool)))
    second = find_steps(other, times, mids, np.full(5, 6.0), 30)
    assert np.array_equal(first.counts, second.counts)
    assert np.array_equal(first.time_shares, second.time_shares)


def test_the_cases_of_the_words(tmp_path):
    """Every time has a case, a drawn time stays in its case, and the file gives the same cases back."""
    shares = np.random.default_rng(1).beta(0.3, 2, 50_000).astype(np.float32)
    shares[:100] = 0
    words = StepWords.fit(shares)
    counts = np.bincount(words.time_cases(shares), minlength=TIME_CASES)
    assert counts[0] == 100 and counts[1:].min() > 0.9 * counts[1:].max()
    for case in range(TIME_CASES):
        assert set(words.time_cases(words.time_values[case])) == {case}
    assert words.time_cases(np.array([0.0, 1.0], dtype=np.float32)).tolist() == [0, TIME_CASES - 1]
    assert words.overshoot_cases(np.array([0, 0.1, 0.25, 0.5, 1, 7])).tolist() == [0, 1, 2, 3, 4, 4]
    write_words({10: words}, "test", tmp_path / "words.json")
    found = read_words(tmp_path / "words.json", [10])[10]
    assert np.array_equal(found.time_bounds, words.time_bounds)
    assert np.array_equal(found.time_values, words.time_values)
