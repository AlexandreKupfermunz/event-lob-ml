"""Where does the file of a week start to be usable?

Normal week: at its first message, the snapshot that CME sends on Sunday.
Broken Sunday (no snapshot flag, wrong queue order): at the Databento snapshot of Monday 00:00 UTC.
What comes before is ignored here, so no later step can use it.
"""

import datetime

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND
from src.normalization import mbo_schema

SUNDAY = 6


def is_broken_sunday(ts_ns, broken_since):
    """True if this time is on a Sunday (UTC) at or after `broken_since` ("2025-12-07")."""
    day = datetime.datetime.fromtimestamp(int(ts_ns) // NANOSECONDS_PER_SECOND, tz=datetime.timezone.utc).date()
    return day.weekday() == SUNDAY and day.isoformat() >= broken_since


def next_midnight_ns(ts_ns):
    """The next 00:00 UTC."""
    day_ns = 24 * 3600 * NANOSECONDS_PER_SECOND
    return (int(ts_ns) // day_ns + 1) * day_ns


def has_flag(rows, flag):
    """True for each row that has this flag."""
    return (rows["flags"] & flag) != 0


def check_first_event(rows):
    """A normal file must start with a snapshot. The R of the CME snapshot has no flag: read the last message."""
    last_rows = np.flatnonzero(has_flag(rows, mbo_schema.FLAG_LAST))
    if len(last_rows) == 0 or not has_flag(rows, mbo_schema.FLAG_SNAPSHOT)[last_rows[0]]:
        raise ValueError("The file does not start with a snapshot: is its Sunday broken? "
                         "See configs/known_data_problems.yaml")


def check_monday_snapshot(rows, row, previous_flags):
    """The cut must be exactly between a complete event and the R of a snapshot."""
    is_start = rows["action"][row] == b"R" and has_flag(rows, mbo_schema.FLAG_SNAPSHOT)[row]
    if not is_start:
        raise ValueError("The first message of Monday 00:00 UTC is not the start of a snapshot")
    if (int(previous_flags) & mbo_schema.FLAG_LAST) == 0:
        raise ValueError("An event is cut in two at Monday 00:00 UTC")


def find_first_row(raw_blocks, broken_since):
    """Number of rows to skip at the start of the file. Reads only what is needed."""
    skipped_rows = 0
    monday_ns = None
    previous_flags = 0
    for rows in raw_blocks:
        if monday_ns is None:
            if not is_broken_sunday(rows["ts_recv"][0], broken_since):
                check_first_event(rows)
                return 0
            monday_ns = next_midnight_ns(rows["ts_recv"][0])
        row = int(np.searchsorted(rows["ts_recv"].astype(np.int64), monday_ns, side="left"))
        if row > 0:
            previous_flags = rows["flags"][row - 1]
        if row < len(rows):
            check_monday_snapshot(rows, row, previous_flags)
            return skipped_rows + row
        skipped_rows = skipped_rows + len(rows)
    raise ValueError("The file stops before Monday 00:00 UTC")


def skip_rows(raw_blocks, row_count):
    """The same blocks, without the first rows of the file."""
    left_to_skip = row_count
    for rows in raw_blocks:
        if left_to_skip >= len(rows):
            left_to_skip = left_to_skip - len(rows)
        else:
            yield rows[left_to_skip:]
            left_to_skip = 0
