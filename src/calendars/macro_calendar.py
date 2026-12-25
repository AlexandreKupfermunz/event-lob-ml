"""Times of the macro numbers, known in advance.

Example at 8:10 on the day of the NFP (8:30): 20 minutes before the next major number.
At 8:45: 15 minutes after it. Far from any number, both values stay at 60.

Protection: a week that nobody checked would also give 60 everywhere, without any warning.
So the program stops if the week of a session is not in `checked_weeks`.
"""

import dataclasses
import datetime

import numpy as np
import yaml

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND, new_york_to_utc_ns

LONGEST_MINUTES = 60.0
NANOSECONDS_PER_MINUTE = 60 * NANOSECONDS_PER_SECOND
OFFICIAL_SITES = ("https://www.bls.gov/", "https://www.federalreserve.gov/")


class UncheckedWeek(ValueError):
    """Nobody has checked the releases of this week."""


@dataclasses.dataclass(frozen=True)
class Release:
    """One macro number. time_ns: UTC. source: link to the official page."""

    date: datetime.date
    time_ns: int
    type: str
    source: str


class MacroCalendar:
    """The releases, and the weeks that were checked on the official sites."""

    def __init__(self, config):
        self.major_types = config["major_types"]
        self.known_types = config["major_types"] + config["other_types"]
        self.checked_sundays = {read_sunday(week["sunday"]) for week in config["checked_weeks"]}
        self.releases = [self._read_release(release) for release in config["releases"]]

    def _read_release(self, release):
        """A mistake in the file must stop the program, not hide a release."""
        date = datetime.date.fromisoformat(release["date"])
        name = release["type"] + " of " + release["date"]
        if release["type"] not in self.known_types:
            raise ValueError("Unknown type in the macro calendar: " + name)
        if not release["source"].startswith(OFFICIAL_SITES):
            raise ValueError("The source is not an official site: " + name)
        if find_sunday(date) not in self.checked_sundays:
            raise ValueError("This release is outside the checked weeks: " + name)
        time_ns = new_york_to_utc_ns(date, datetime.time.fromisoformat(release["time"]))
        return Release(date, time_ns, release["type"], release["source"])

    def require_checked(self, session_date):
        """Stops if nobody checked the week of this session. No release and not checked are not the same."""
        sunday = find_sunday(session_date)
        if sunday not in self.checked_sundays:
            raise UncheckedWeek("The macro releases of the week of " + sunday.isoformat() + " are not checked. "
                                "Complete configs/calendars/macro_releases.yaml first.")

    def major_releases(self, sunday):
        """The major releases of one checked week, in order."""
        self.require_checked(sunday)
        found = [release for release in self.releases
                 if release.type in self.major_types and find_sunday(release.date) == sunday]
        return sorted(found, key=lambda release: release.time_ns)


def find_sunday(date):
    """The Sunday that starts the week of this date. A Sunday gives itself."""
    days_after_sunday = (date.weekday() + 1) % 7
    return date - datetime.timedelta(days=days_after_sunday)


def read_sunday(text):
    """The date of a checked week. It must be a Sunday."""
    date = datetime.date.fromisoformat(text)
    if find_sunday(date) != date:
        raise ValueError("A checked week must start on a Sunday: " + text)
    return date


def load_calendar(path):
    """Reads the calendar file."""
    with open(path, "r", encoding="utf-8") as handle:
        return MacroCalendar(yaml.safe_load(handle))


def load_major_times(path, session_date):
    """UTC times of the major numbers, in order, for the features of one session.

    The session is asked only for the protection: its week must be checked.
    """
    calendar = load_calendar(path)
    calendar.require_checked(session_date)
    times = [release.time_ns for release in calendar.releases if release.type in calendar.major_types]
    return np.array(sorted(times), dtype=np.int64)


def minutes_to_release(times_ns, release_times):
    """Minutes before the next number, at most 60. The time of the number itself is not before it."""
    result = np.full(len(times_ns), LONGEST_MINUTES)
    for release_ns in release_times:
        minutes = (release_ns - times_ns) / NANOSECONDS_PER_MINUTE
        is_before = minutes > 0
        result[is_before] = np.minimum(result[is_before], minutes[is_before])
    return result


def minutes_since_release(times_ns, release_times):
    """Minutes after the last number, at most 60."""
    result = np.full(len(times_ns), LONGEST_MINUTES)
    for release_ns in release_times:
        minutes = (times_ns - release_ns) / NANOSECONDS_PER_MINUTE
        is_after = minutes >= 0
        result[is_after] = np.minimum(result[is_after], minutes[is_after])
    return result
