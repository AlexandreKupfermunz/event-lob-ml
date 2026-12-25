"""The weeks of the project: their sessions, their contracts, and the bounds of their download."""

import dataclasses
import datetime

from src.calendars.cme_sessions import CUT_TIME, NANOSECONDS_PER_SECOND, new_york_to_utc_ns
from src.calendars.contracts import find_week_contract

SUNDAY = 6
SESSIONS_PER_WEEK = 5
FINAL_TEST = "final test"


@dataclasses.dataclass(frozen=True)
class Week:
    """One week of the plan. contracts: {market: contract}, in the order of the merged stream."""

    sunday: datetime.date
    role: str
    contracts: dict

    @property
    def name(self):
        """Its Sunday, as a text."""
        return self.sunday.isoformat()

    @property
    def session_names(self):
        """Monday to Friday. A session has the name of its closing day."""
        return list_week_sessions(self.sunday)


def list_week_sessions(sunday):
    """Names of the 5 sessions of a week."""
    if sunday.weekday() != SUNDAY:
        raise ValueError("A week must start on a Sunday: " + sunday.isoformat())
    return [(sunday + datetime.timedelta(days=number + 1)).isoformat() for number in range(SESSIONS_PER_WEEK)]


def find_week(weeks_config, sunday_text):
    """The week of the plan that starts on this Sunday."""
    for week_config in weeks_config["weeks"]:
        if week_config["sunday"] == sunday_text:
            sunday = datetime.date.fromisoformat(sunday_text)
            contracts = {market: find_week_contract(market, sunday) for market in weeks_config["markets"]}
            return Week(sunday, week_config["role"], contracts)
    raise ValueError("This week is not in configs/weeks.yaml: " + sunday_text)


def build_week_bounds(sunday):
    """Sunday 00:00 UTC to Friday 17:30 New York, as UTC texts. The daylight saving time is handled."""
    friday = datetime.date.fromisoformat(list_week_sessions(sunday)[-1])
    end_seconds = new_york_to_utc_ns(friday, CUT_TIME) // NANOSECONDS_PER_SECOND
    end = datetime.datetime.fromtimestamp(end_seconds, tz=datetime.timezone.utc)
    return sunday.isoformat() + "T00:00:00Z", end.strftime("%Y-%m-%dT%H:%M:%SZ")


def expand_weeks(config, weeks_field, sessions_field):
    """Replaces a list of Sundays by the list of their sessions. Without this list, nothing changes."""
    if weeks_field not in config:
        return config
    if sessions_field in config:
        raise ValueError("Give `" + sessions_field + "` or `" + weeks_field + "`, not both")
    expanded = dict(config)
    expanded[sessions_field] = []
    for sunday_text in expanded.pop(weeks_field):
        expanded[sessions_field] += list_week_sessions(datetime.date.fromisoformat(sunday_text))
    return expanded


def expand_training_weeks(config):
    """A training config can give weeks (Sundays) instead of the list of all the sessions.

    `training_weeks` gives `training`, and `validation_weeks` gives `validation_days`.
    """
    return expand_weeks(expand_weeks(config, "training_weeks", "training"), "validation_weeks", "validation_days")
