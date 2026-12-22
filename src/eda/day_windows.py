"""Cuts one session into parts of the day, in New York time."""

import dataclasses
import datetime

import numpy as np

from src.calendars.cme_sessions import OPEN_TIME, build_session, new_york_to_utc_ns

OUTSIDE = -1


@dataclasses.dataclass(frozen=True)
class DayWindow:
    """One part of the day. Bounds are UTC nanoseconds, [start, end)."""

    name: str
    start_ns: int
    end_ns: int


def to_utc_ns(session_date, time_text):
    """Converts "HH:MM" in New York to UTC. From 18:00, it is the evening before."""
    time_of_day = datetime.time.fromisoformat(time_text)
    if time_of_day >= OPEN_TIME:
        day = session_date - datetime.timedelta(days=1)
    else:
        day = session_date
    return new_york_to_utc_ns(day, time_of_day)


def build_window_names(limits):
    """Names of the windows: ["18:00", "03:00"] gives ["18:00-03:00"]."""
    names = []
    for number in range(len(limits) - 1):
        names.append(limits[number] + "-" + limits[number + 1])
    return names


def build_day_windows(session_date, limits):
    """Builds the windows of one session. They must cover it from the open to the close."""
    session = build_session(session_date)
    bounds = [to_utc_ns(session_date, text) for text in limits]
    if bounds[0] != session.open_ns or bounds[-1] != session.close_ns:
        raise ValueError("The windows must start at the open and end at the close")
    windows = []
    for number, name in enumerate(build_window_names(limits)):
        if bounds[number] >= bounds[number + 1]:
            raise ValueError("The limits of the windows are not in order")
        windows.append(DayWindow(name, bounds[number], bounds[number + 1]))
    return windows


def label_times(ts_ns, windows):
    """Gives the number of the window of each time. OUTSIDE = before the open or after the close."""
    bounds = [window.start_ns for window in windows]
    bounds.append(windows[-1].end_ns)
    labels = np.searchsorted(bounds, ts_ns, side="right") - 1
    labels[labels == len(windows)] = OUTSIDE
    return labels.astype(np.int8)
