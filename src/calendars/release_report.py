"""Report: messages per minute around each macro release of a week."""

import datetime

from src.calendars.cme_sessions import NEW_YORK
from src.calendars.release_activity import MINUTES_AROUND, SMALLEST_JUMP

HEADER = [
    "| Market | Session | Messages in the minute | Usual minute | Jump | Busiest minute | Result |",
    "|---|---|---|---|---|---|---|",
]


def describe_result(session_name, release, activity):
    """Only the day of the release is judged."""
    if session_name != release.date.isoformat():
        return "comparison"
    if activity.is_good():
        return "**good**"
    return "**problem**"


def build_row(market, session_name, release, activity):
    """One line of the table."""
    return "| {} | {} | {:,} | {:,.0f} | {:.1f} | {:+d} min | {} |".format(
        market, session_name, activity.release_count, activity.usual_count, activity.jump,
        activity.busiest_minute, describe_result(session_name, release, activity))


def build_report(week, measures):
    """measures: list of (release, {(market, session): activity}). Returns the text and the problems."""
    lines = [
        "# Macro releases of the week of " + week.name, "",
        "Rule: on the day of the release, its minute has at least {:.0f} times the messages of a usual minute "
        "(median of the {} minutes before), and it is the busiest from {} minutes before to {} minutes after.".format(
            SMALLEST_JUMP, MINUTES_AROUND, MINUTES_AROUND, MINUTES_AROUND),
        "The other days show the same minute, only to compare: they can have a smaller number at the same time.", "",
    ]
    problems = []
    if len(measures) == 0:
        lines.append("No major release this week (checked on the official sites). Nothing to measure.")
    for release, activities in measures:
        local_time = datetime.datetime.fromtimestamp(release.time_ns // 10**9, tz=NEW_YORK)
        title = release.type + ", " + local_time.strftime("%Y-%m-%d %H:%M") + " New York"
        lines += ["## " + title, "", "Source: " + release.source, ""] + HEADER
        for (market, session_name), activity in activities.items():
            lines.append(build_row(market, session_name, release, activity))
            if session_name == release.date.isoformat() and not activity.is_good():
                problems.append(title + ": no jump for " + market)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n", problems
