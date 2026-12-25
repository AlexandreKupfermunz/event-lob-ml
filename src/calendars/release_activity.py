"""Is the time of a release right? The activity must jump at its minute.

Rule, fixed before looking at the data (journal, 2026-12-25). For each market:
1. the minute of the release has at least 3 times the messages of a usual minute
   (median of the 30 minutes before),
2. it is the busiest minute from 30 minutes before to 30 minutes after.
Example: 9,000 messages at 8:30, and a median of 1,500 from 8:00 to 8:29. The jump is 6.

A wrong day, a wrong hour or a mistake of daylight saving time does not pass this check.
"""

import dataclasses

import numpy as np
import pyarrow.parquet as pq

from src.calendars.macro_calendar import NANOSECONDS_PER_MINUTE

MINUTES_AROUND = 30
SMALLEST_JUMP = 3.0


@dataclasses.dataclass(frozen=True)
class ReleaseActivity:
    """Messages per minute around one time. counts[MINUTES_AROUND] is the minute of the release."""

    counts: np.ndarray

    @property
    def release_count(self):
        """Messages during the minute of the release."""
        return int(self.counts[MINUTES_AROUND])

    @property
    def usual_count(self):
        """Median of the minutes before."""
        return float(np.median(self.counts[:MINUTES_AROUND]))

    @property
    def jump(self):
        """How many usual minutes in the minute of the release."""
        if self.usual_count == 0:
            return 0.0
        return self.release_count / self.usual_count

    @property
    def busiest_minute(self):
        """The busiest minute, counted from the release. 0 = the minute of the release."""
        return int(np.argmax(self.counts)) - MINUTES_AROUND

    def is_good(self):
        """The two conditions of the rule."""
        return self.jump >= SMALLEST_JUMP and self.busiest_minute == 0


def read_message_times(path):
    """Receive times of the real messages of one session, without the snapshots."""
    table = pq.read_table(path, columns=["ts_recv_ns", "is_snapshot"])
    times = table["ts_recv_ns"].to_numpy()
    is_snapshot = table["is_snapshot"].to_numpy()
    return times[~is_snapshot]


def measure_activity(message_times, release_ns):
    """Counts the messages of each minute around a release. The times must be in order."""
    minutes = np.arange(-MINUTES_AROUND, MINUTES_AROUND + 1)
    bounds = release_ns + minutes * NANOSECONDS_PER_MINUTE
    return ReleaseActivity(np.diff(np.searchsorted(message_times, bounds, side="left")))
