"""CME equity index sessions: which session does a message belong to?

A session is named after its closing day (the CME trade date): the session that
opens on Sunday at 18:00 ET and closes on Monday at 17:00 ET is "Monday".

The files are cut at 17:30 ET, in the middle of the daily break, because:
- just after 17:00:00 ET, CME cancels all the day orders (end of the old session),
- from 17:45 ET, new orders arrive before the open (start of the next session).
Cutting at exactly 17:00 or 18:00 would put one of these two groups in the wrong file.

Known limit: CME holidays are not handled yet (needed for 2025-02-17).
"""

import dataclasses
import datetime
import zoneinfo

import numpy as np

NEW_YORK = zoneinfo.ZoneInfo("America/New_York")
OPEN_TIME = datetime.time(18, 0)
CLOSE_TIME = datetime.time(17, 0)
CUT_TIME = datetime.time(17, 30)

NANOSECONDS_PER_SECOND = 1_000_000_000
SATURDAY = 5


@dataclasses.dataclass(frozen=True)
class CmeSession:
    """One session. All times are UTC nanoseconds, bounds are [start, end)."""

    session_date: datetime.date
    start_ns: int    # first instant that belongs to the file (previous cut)
    open_ns: int     # 18:00 ET, start of continuous trading
    close_ns: int    # 17:00 ET, end of continuous trading
    end_ns: int      # 17:30 ET, cut with the next session


def new_york_to_utc_ns(day, time_of_day):
    """Converts a New York date and time to UTC nanoseconds (handles daylight saving)."""
    local_time = datetime.datetime.combine(day, time_of_day, tzinfo=NEW_YORK)
    return int(local_time.timestamp()) * NANOSECONDS_PER_SECOND


def previous_weekday(day):
    """Returns the weekday before this day. Monday gives Friday."""
    result = day - datetime.timedelta(days=1)
    while result.weekday() >= SATURDAY:
        result = result - datetime.timedelta(days=1)
    return result


def next_weekday_or_same(day):
    """Returns the same day, or the next Monday for a Saturday or a Sunday."""
    result = day
    while result.weekday() >= SATURDAY:
        result = result + datetime.timedelta(days=1)
    return result


def build_session(session_date):
    """Builds the bounds of the session that closes on this date."""
    evening_before = session_date - datetime.timedelta(days=1)
    session = CmeSession(
        session_date=session_date,
        start_ns=new_york_to_utc_ns(previous_weekday(session_date), CUT_TIME),
        open_ns=new_york_to_utc_ns(evening_before, OPEN_TIME),
        close_ns=new_york_to_utc_ns(session_date, CLOSE_TIME),
        end_ns=new_york_to_utc_ns(session_date, CUT_TIME),
    )
    return session


def find_session(ts_ns):
    """Finds the session of one UTC timestamp in nanoseconds.

    The weekend belongs to Monday. So the weekly CME snapshot of Sunday morning
    goes at the start of the Monday file, where the book needs it.
    """
    utc_time = datetime.datetime.fromtimestamp(
        int(ts_ns) // NANOSECONDS_PER_SECOND, tz=datetime.timezone.utc,
    )
    local_time = utc_time.astimezone(NEW_YORK)
    day = local_time.date()
    if local_time.time() >= CUT_TIME:
        day = day + datetime.timedelta(days=1)
    return build_session(next_weekday_or_same(day))


def split_by_session(ts_recv_ns):
    """Cuts a block of messages into sessions.

    Returns a list of (session, first_row, end_row), end_row excluded.
    Times must never go back: this is checked, because the cut uses a binary search.
    """
    if len(ts_recv_ns) == 0:
        return []
    if np.any(ts_recv_ns[1:] < ts_recv_ns[:-1]):
        raise ValueError("ts_recv goes back in time: the sessions cannot be cut safely")

    parts = []
    first_row = 0
    while first_row < len(ts_recv_ns):
        session = find_session(ts_recv_ns[first_row])
        end_row = int(np.searchsorted(ts_recv_ns, session.end_ns, side="left"))
        parts.append((session, first_row, end_row))
        first_row = end_row
    return parts
