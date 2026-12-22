"""Text helpers of the phase 4 report: tables, numbers, durations, groups of windows."""

import numpy as np

from src.events.merge_report import format_row

ALL = "All"
MINUTES_FROM_MIDNIGHT_TO_OPEN = 18 * 60


def build_table(headers, rows):
    """A Markdown table. The first column is text, the others are numbers."""
    lines = [format_row(headers[0], headers[1:]), "|---|" + "---:|" * (len(headers) - 1)]
    for row in rows:
        lines.append(format_row(row[0], row[1:]))
    return lines + [""]


def number_text(value, decimals):
    """A number with a fixed number of decimals."""
    if not np.isfinite(value):
        return "n/a"
    return "{:,.{}f}".format(value, decimals)


def percent_text(value, decimals=1):
    """0.123 gives 12.3%."""
    if not np.isfinite(value):
        return "n/a"
    return "{:.{}f}%".format(100 * value, decimals)


def duration_text(nanoseconds):
    """A duration with a readable unit."""
    if not np.isfinite(nanoseconds):
        return "n/a"
    if nanoseconds < 1e6:
        return "{:.3g} us".format(nanoseconds / 1e3)
    if nanoseconds < 1e9:
        return "{:.3g} ms".format(nanoseconds / 1e6)
    if nanoseconds < 1e12:
        return "{:.3g} s".format(nanoseconds / 1e9)
    return "{:,.0f} s".format(nanoseconds / 1e9)


def minute_text(minute):
    """New York time of a minute of the session. Minute 0 is 18:00."""
    minute_of_day = (minute + MINUTES_FROM_MIDNIGHT_TO_OPEN) % (24 * 60)
    return "{:02d}:{:02d}".format(minute_of_day // 60, minute_of_day % 60)


def window_groups(results):
    """Each window alone, then all of them. Returns a list of (name, places)."""
    groups = [(name, [place]) for place, name in enumerate(results.window_names)]
    groups.append((ALL, list(range(len(results.window_names)))))
    return groups


def pool(array, market, places):
    """Adds the counts of all the sessions and of some windows, for one market."""
    return np.sum(array[:, market][:, places], axis=(0, 1))


def minutes_of_window(results, place):
    """First and last minute of a window, counted from the open."""
    minutes = []
    for text in results.config["windows"][place:place + 2]:
        hours, rest = text.split(":")
        minutes.append((int(hours) * 60 + int(rest) - MINUTES_FROM_MIDNIGHT_TO_OPEN) % (24 * 60))
    return minutes[0], minutes[1]
