"""Tests of the macro calendar: times, protection of the weeks that are not checked, jump of the activity."""

import copy
import datetime
import pathlib

import numpy as np
import pytest
import yaml

from src.calendars.macro_calendar import (
    MacroCalendar, find_sunday, load_calendar, load_major_times, minutes_since_release, minutes_to_release,
)
from src.calendars.release_activity import measure_activity
from src.calendars.release_report import build_report
from src.calendars.weeks import find_week

SECOND = 1_000_000_000
MINUTE = 60 * SECOND
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
REAL_PATH = PROJECT_ROOT / "configs/calendars/macro_releases.yaml"
WEEKS = yaml.safe_load((PROJECT_ROOT / "configs/weeks.yaml").read_text(encoding="utf-8"))
SMALL_CONFIG = {
    "major_types": ["NFP"],
    "other_types": ["JOLTS"],
    "checked_weeks": [{"sunday": "2025-02-02"}, {"sunday": "2025-03-23"}],
    "releases": [
        {"date": "2025-02-04", "time": "10:00", "type": "JOLTS", "source": "https://www.bls.gov/a"},
        {"date": "2025-02-07", "time": "08:30", "type": "NFP", "source": "https://www.bls.gov/b"},
    ],
}


def to_ns(*parts):
    """UTC time in nanoseconds."""
    return int(datetime.datetime(*parts, tzinfo=datetime.timezone.utc).timestamp()) * SECOND


def test_minutes_around_a_release(tmp_path):
    path = tmp_path / "macro.yaml"
    path.write_text(yaml.safe_dump(SMALL_CONFIG), encoding="utf-8")
    releases = load_major_times(path, datetime.date(2025, 2, 3))
    assert releases.tolist() == [to_ns(2025, 2, 7, 13, 30)]
    times = releases[0] + np.array([-120, -20, 0, 15]) * MINUTE
    assert minutes_to_release(times, releases).tolist() == [60, 20, 60, 60]
    assert minutes_since_release(times, releases).tolist() == [60, 60, 0, 15]


def test_a_week_that_is_not_checked_stops_the_program(tmp_path):
    path = tmp_path / "macro.yaml"
    path.write_text(yaml.safe_dump(SMALL_CONFIG), encoding="utf-8")
    load_major_times(path, datetime.date(2025, 3, 28))       # checked, without any release
    with pytest.raises(ValueError, match="2025-03-30 are not checked"):
        load_major_times(path, datetime.date(2025, 3, 31))


@pytest.mark.parametrize("field, value, message", [
    ("type", "NPF", "Unknown type"),
    ("source", "https://www.example.com/", "not an official site"),
    ("date", "2025-02-14", "outside the checked weeks"),
])
def test_a_mistake_in_the_file_stops_the_program(field, value, message):
    config = copy.deepcopy(SMALL_CONFIG)
    config["releases"][1][field] = value
    with pytest.raises(ValueError, match=message):
        MacroCalendar(config)


def test_a_checked_week_starts_on_a_sunday():
    config = copy.deepcopy(SMALL_CONFIG)
    config["checked_weeks"][0]["sunday"] = "2025-02-03"
    with pytest.raises(ValueError, match="Sunday"):
        MacroCalendar(config)
    assert find_sunday(datetime.date(2025, 2, 2)) == datetime.date(2025, 2, 2)
    assert find_sunday(datetime.date(2025, 2, 8)) == datetime.date(2025, 2, 2)


def test_the_real_calendar_covers_the_plan():
    """The 14 weeks are checked. The UTC times are written by hand: winter and summer time."""
    calendar = load_calendar(REAL_PATH)
    found = []
    for week in WEEKS["weeks"]:
        for release in calendar.major_releases(datetime.date.fromisoformat(week["sunday"])):
            found.append((release.type, release.time_ns))
    assert found == [
        ("NFP", to_ns(2025, 2, 7, 13, 30)),
        ("CPI", to_ns(2025, 5, 13, 12, 30)),
        ("CPI", to_ns(2026, 1, 13, 13, 30)),
        ("NFP", to_ns(2026, 3, 6, 13, 30)),
        ("CPI", to_ns(2026, 6, 10, 12, 30)),
        ("FOMC", to_ns(2026, 7, 29, 18, 0)),
        ("FOMC", to_ns(2026, 9, 16, 18, 0)),
        ("NFP", to_ns(2026, 11, 6, 13, 30)),
    ]


def make_messages(release_ns, busy_minute):
    """2 messages per minute, and 10 in the busy minute."""
    times = []
    for minute in range(-40, 40):
        count = 2
        if minute == busy_minute:
            count = 10
        times += [release_ns + minute * MINUTE + number * SECOND for number in range(count)]
    return np.array(times)


def test_jump_at_the_right_minute_only():
    release_ns = to_ns(2026, 1, 13, 13, 30)
    good = measure_activity(make_messages(release_ns, 0), release_ns)
    assert (good.release_count, good.usual_count, good.jump, good.busiest_minute) == (10, 2.0, 5.0, 0)
    assert good.is_good()
    late = measure_activity(make_messages(release_ns, 1), release_ns)
    assert late.busiest_minute == 1 and not late.is_good()
    assert not measure_activity(np.array([], dtype=np.int64), release_ns).is_good()


def test_report_judges_only_the_day_of_the_release():
    week = find_week(WEEKS, "2026-01-11")
    release = load_calendar(REAL_PATH).major_releases(week.sunday)[0]
    good = measure_activity(make_messages(release.time_ns, 0), release.time_ns)
    bad = measure_activity(make_messages(release.time_ns, 5), release.time_ns)
    text, problems = build_report(week, [(release, {("NQ", "2026-01-12"): bad, ("NQ", "2026-01-13"): good})])
    assert problems == [] and "| NQ | 2026-01-12 | 2 | 2 | 1.0 | +5 min | comparison |" in text
    text, problems = build_report(week, [(release, {("ES", "2026-01-13"): bad})])
    assert problems == ["CPI, 2026-01-13 08:30 New York: no jump for ES"]
    assert "No major release" in build_report(week, [])[0]
