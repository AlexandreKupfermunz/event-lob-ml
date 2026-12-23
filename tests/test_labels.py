"""Tests of the triple barrier labels on small cases computed by hand."""

import datetime

import numpy as np
import pytest

from src.calendars.cme_sessions import CmeSession
from src.eda.quotes import Quotes
from src.labels.price_path import NOT_FOUND, FirstReach, PricePath
from src.labels.splits import keep_for_training
from src.labels.triple_barrier import (
    DOWN, NEITHER, UP, Decisions, build_decision_times, label_decisions, round_barriers,
)
from src.labels.volatility import DayProfile, VolatilityForecast, fit_profile, flat_profile, squared_moves

SECOND = 1_000_000_000


class FixedForecast:
    """Always expects the same move."""

    def __init__(self, move):
        self.move = move

    def expected_move(self, times_ns, horizon_seconds):
        return np.full(len(times_ns), float(self.move))


def make_quotes(rows):
    """rows: (second, bid, ask)."""
    seconds, bid, ask = np.array(rows, dtype=np.float64).T
    return Quotes((seconds * SECOND).astype(np.int64), bid, ask, ask > bid)


def make_session(seconds):
    """A session that opens at 0."""
    return CmeSession(datetime.date(2025, 2, 3), 0, 0, seconds * SECOND, seconds * SECOND)


def label_first_decision(rows, barrier=4, horizon=60, session_seconds=60):
    """Label of the decision taken at second 0."""
    quotes = make_quotes(rows)
    path = PricePath(quotes)
    decisions = Decisions(quotes, path, FixedForecast(barrier), make_session(session_seconds), horizon, 60)
    labels = label_decisions(path, decisions, 1.0)
    return {name: values[0] for name, values in labels.items()}


def random_quotes(seed, count=5000, seconds=1000):
    """A random walk with a spread of 1 tick."""
    generator = np.random.default_rng(seed)
    times = np.sort(generator.integers(1, seconds * SECOND, count))
    times[0] = 0
    bid = 1000.0 + np.cumsum(generator.integers(-1, 2, count))
    return Quotes(times, bid, bid + 1, np.ones(count, dtype=bool))


def test_first_reach_equals_a_simple_loop():
    generator = np.random.default_rng(3)
    values = generator.integers(0, 100, 137)
    first_rows = generator.integers(0, 138, 2000)
    targets = generator.integers(0, 110, 2000)
    found = FirstReach(values).search(first_rows, targets)
    for first_row, target, row in zip(first_rows, targets, found):
        expected = NOT_FOUND
        for candidate in range(first_row, len(values)):
            if values[candidate] >= target:
                expected = candidate
                break
        assert row == expected


def test_up_is_touched_first():
    result = label_first_decision([(0, 100, 102), (10, 104, 106), (20, 90, 92)])
    assert result["label"] == UP
    assert result["exit_ts_ns"] == 10 * SECOND
    assert result["exit_move_ticks"] == 4


def test_down_is_touched_first():
    result = label_first_decision([(0, 100, 102), (10, 96, 98), (20, 110, 112)])
    assert result["label"] == DOWN
    assert result["exit_move_ticks"] == -4


def test_neither_exits_at_the_end_of_the_horizon():
    result = label_first_decision([(0, 100, 102), (10, 102, 104), (61, 120, 122)])
    assert result["label"] == NEITHER
    assert result["exit_ts_ns"] == 60 * SECOND
    assert result["exit_move_ticks"] == 2


def test_touch_exactly_at_the_end_counts():
    result = label_first_decision([(0, 100, 102), (60, 104, 106)])
    assert result["label"] == UP


def test_a_jump_exits_at_the_real_price_and_the_real_spread():
    result = label_first_decision([(0, 100, 102), (10, 109, 115)])
    assert result["exit_move_ticks"] == 11
    assert result["exit_spread_ticks"] == 6


def test_a_crossed_book_never_touches_a_barrier():
    result = label_first_decision([(0, 100, 102), (10, 120, 110), (20, 101, 103)])
    assert result["label"] == NEITHER


def test_barriers_are_on_the_grid_of_the_mid_price():
    assert round_barriers(np.array([0.2, 4.0, 4.1, 4.6])).tolist() == [1.0, 4.0, 4.5, 5.0]


def test_a_label_never_crosses_the_close():
    times = build_decision_times(make_session(100), 60, 1)
    assert times[-1] == 40 * SECOND


def test_profile_moves_the_expected_move_before_the_open():
    # The example of volatility.py: 2 ticks per 10 s, profile 0.5 then 4.
    profile = DayProfile([0.5, 4.0], 1800)
    squares = np.full(360, 4.0)
    forecast = VolatilityForecast(squares, profile, 0, 10, 1800, 600)
    expected = forecast.expected_move(np.array([1800 * SECOND]), 60)
    assert expected[0] == pytest.approx(np.sqrt(192))


def test_profile_is_not_changed_by_a_nervous_day():
    calm = np.repeat([1.0, 3.0], 6)
    profile = fit_profile([calm, 100 * calm], 10, 60)
    assert profile.shape.tolist() == [0.5, 1.5]


def test_no_expected_move_without_enough_past():
    forecast = VolatilityForecast(np.ones(360), flat_profile(3600, 900), 0, 10, 1800, 600)
    expected = forecast.expected_move(np.array([599, 600]) * SECOND, 60)
    assert np.isnan(expected[0])
    assert expected[1] == pytest.approx(np.sqrt(6))


def build_all(quotes, profile):
    """Decisions and labels of a fake session of 960 seconds."""
    session = make_session(960)
    path = PricePath(quotes)
    squares = squared_moves(path, session.open_ns, session.close_ns, 10)
    forecast = VolatilityForecast(squares, profile, 0, 10, 300, 100)
    decisions = Decisions(quotes, path, forecast, session, 60, 1)
    return decisions, label_decisions(path, decisions, 1.0)


def test_the_future_never_changes_the_barriers():
    """Everything after 500 s is replaced: what is known before must not move."""
    profile = flat_profile(960, 120)
    quotes = random_quotes(1)
    other = random_quotes(1)
    is_after = other.ts_ns > 500 * SECOND
    other.mid[is_after] = other.mid[is_after] + 50 * np.sin(np.arange(np.count_nonzero(is_after)))
    first, first_labels = build_all(quotes, profile)
    second, second_labels = build_all(other, profile)

    is_before = first.times_ns <= 500 * SECOND
    np.testing.assert_array_equal(first.expected_moves[is_before], second.expected_moves[is_before])
    np.testing.assert_array_equal(first_labels["barrier_ticks"][is_before], second_labels["barrier_ticks"][is_before])
    # A label that ends before the change must not move either. The later ones must.
    is_finished = first.end_ns <= 500 * SECOND
    np.testing.assert_array_equal(first_labels["label"][is_finished], second_labels["label"][is_finished])
    assert np.any(first_labels["label"][~is_finished] != second_labels["label"][~is_finished])


def test_labels_equal_a_simple_walk():
    """The fast search gives the same labels as a loop on every quote."""
    quotes = random_quotes(2)
    decisions, labels = build_all(quotes, flat_profile(960, 120))
    for number in range(0, len(decisions.times_ns), 7):
        expected = NEITHER
        for row in range(len(quotes.ts_ns)):
            if quotes.ts_ns[row] > decisions.times_ns[number] and quotes.ts_ns[row] <= decisions.end_ns[number]:
                move = quotes.mid[row] - decisions.mids[number]
                if abs(move) >= labels["barrier_ticks"][number]:
                    expected = int(np.sign(move))
                    break
        assert labels["label"][number] == expected


def test_purging_and_embargo():
    # The example of splits.py: test from 12:00 to 13:00, horizon 5 minutes, embargo 30 minutes.
    minutes = np.array([714, 715, 718, 750, 780, 809, 810])
    keep = keep_for_training(minutes, minutes + 5, 720, 780, 30)
    assert keep.tolist() == [True, False, False, False, False, False, True]
