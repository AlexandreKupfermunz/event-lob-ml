"""Describes the features on the training days that are common to the two rounds. No label is read."""

import datetime

import numpy as np

from src.eda.day_windows import to_utc_ns
from src.eda.report_text import build_table, number_text, percent_text

# Not a feature of any version, or the copy of another column.
HIDDEN = ["decision_ts_ns", "mid_ticks", "own_spread_ticks", "own_fast_messages", "other_fast_duration"]


def select_rows(columns, session_name, window):
    """The rows of one part of the day."""
    day = datetime.date.fromisoformat(session_name)
    times = columns["decision_ts_ns"]
    is_kept = (times >= to_utc_ns(day, window[0])) & (times < to_utc_ns(day, window[1]))
    return {name: values[is_kept] for name, values in columns.items()}


def describe(values):
    """Missing share, 5% / 50% / 95% points."""
    known = values[np.isfinite(values)]
    missing = 1 - len(known) / len(values)
    if len(known) == 0:
        return [percent_text(missing), "", "", ""]
    points = np.percentile(known, [5, 50, 95])
    return [percent_text(missing)] + [number_text(point, 2) for point in points]


def build_report(config, columns_by_session):
    """The whole report, in Markdown."""
    window = config["report_window"]
    parts = []
    for session_name in config["report_sessions"]:
        parts.append(select_rows(columns_by_session[session_name], session_name, window))
    rows = []
    for name in parts[0]:
        if name not in HIDDEN:
            values = np.concatenate([part[name] for part in parts])
            rows.append([name] + describe(values))
    lines = [
        "# Phase 6: features of " + config["target"]["name"], "",
        "Written by `scripts/build_features.py`. Do not edit by hand. No label is used here.", "",
        "Sessions: " + ", ".join(config["report_sessions"]) + ", " + "-".join(window) + " in New York. "
        "These days are training days in the two rounds.",
        "own = " + config["target"]["name"] + ", other = " + config["other"]["name"] + ". "
        "fast = time of the last " + str(config["fast_messages"]) + " messages of "
        + config["target"]["name"] + ". The number at the end of a name is a number of seconds.",
        "bp = basis points. These columns are divided by the barrier before the training.", "",
    ]
    lines += build_table(["Feature", "Missing", "5%", "Median", "95%"], rows)
    return "\n".join(lines).rstrip() + "\n"
