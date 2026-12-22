"""Tests of the CME session cut."""

import datetime

import numpy as np
import pytest

from src.calendars import cme_sessions


def to_ns(text):
    """Converts an ISO time with an offset to UTC nanoseconds."""
    return int(datetime.datetime.fromisoformat(text).timestamp()) * 1_000_000_000


@pytest.mark.parametrize("utc_time, expected_date", [
    ("2025-02-02T13:51:53+00:00", "2025-02-03"),    # weekly snapshot, Sunday morning
    ("2025-02-02T22:00:30+00:00", "2025-02-03"),    # orders before the Sunday open
    ("2025-02-02T23:00:00+00:00", "2025-02-03"),    # Sunday open
    ("2025-02-04T00:00:00+00:00", "2025-02-04"),    # daily snapshot: midnight UTC, not New York
    ("2025-02-03T22:00:00+00:00", "2025-02-03"),    # day orders cancelled at the close
    ("2025-02-03T22:45:00+00:00", "2025-02-04"),    # orders before the next open
    ("2025-02-07T21:59:59+00:00", "2025-02-07"),    # Friday close
    ("2025-02-07T23:00:00+00:00", "2025-02-10"),    # Friday evening goes to Monday
])
def test_find_session(utc_time, expected_date):
    """Each moment goes to the right session."""
    session = cme_sessions.find_session(to_ns(utc_time))
    assert session.session_date.isoformat() == expected_date
    assert session.start_ns <= to_ns(utc_time) < session.end_ns


def test_daylight_saving_time():
    """18:00 in New York is 23:00 UTC in winter and 22:00 UTC in summer."""
    winter = cme_sessions.build_session(datetime.date(2025, 2, 4))
    summer = cme_sessions.build_session(datetime.date(2025, 7, 8))
    assert winter.open_ns == to_ns("2025-02-03T23:00:00+00:00")
    assert summer.open_ns == to_ns("2025-07-07T22:00:00+00:00")


def test_sessions_touch_each_other():
    """No hole and no overlap between Friday and Monday."""
    friday = cme_sessions.build_session(datetime.date(2025, 2, 7))
    monday = cme_sessions.build_session(datetime.date(2025, 2, 10))
    assert friday.end_ns == monday.start_ns


def test_split_keeps_all_rows():
    """The parts cover all the rows, in order."""
    times = np.array([
        to_ns("2025-02-03T21:00:00+00:00"),
        to_ns("2025-02-03T22:00:00+00:00"),
        to_ns("2025-02-03T22:45:00+00:00"),
    ])
    parts = cme_sessions.split_by_session(times)
    assert [(first, end) for session, first, end in parts] == [(0, 2), (2, 3)]


def test_split_refuses_time_going_back():
    """A time that goes back must stop the program."""
    with pytest.raises(ValueError):
        cme_sessions.split_by_session(np.array([2_000_000_000, 1_000_000_000]))
