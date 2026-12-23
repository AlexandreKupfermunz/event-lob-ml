"""Times of the macro numbers, known in advance.

Example at 8:10 on the day of the NFP (8:30): 20 minutes before the next major number.
At 8:45: 15 minutes after it. Far from any number, both values stay at 60.
"""

import datetime

import numpy as np
import yaml

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND, new_york_to_utc_ns

LONGEST_MINUTES = 60.0
NANOSECONDS_PER_MINUTE = 60 * NANOSECONDS_PER_SECOND


def load_major_times(path):
    """UTC times of the major numbers, in order."""
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    times = []
    for release in config["releases"]:
        if release["type"] in config["major_types"]:
            day = datetime.date.fromisoformat(release["date"])
            time_of_day = datetime.time.fromisoformat(release["time"])
            times.append(new_york_to_utc_ns(day, time_of_day))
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
