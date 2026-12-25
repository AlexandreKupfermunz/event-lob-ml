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


def join_window(columns_by_session, session_names, window):
    """name -> values of all the sessions, in one part of the day."""
    parts = [select_rows(columns_by_session[name], name, window) for name in session_names]
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def find_missing_features(columns, largest_share):
    """Names of the columns with too many empty values."""
    names = []
    for name, values in columns.items():
        if 1 - np.mean(np.isfinite(values)) > largest_share:
            names.append(name)
    return names


def build_table_lines(columns):
    """One line per feature."""
    rows = [[name] + describe(values) for name, values in columns.items() if name not in HIDDEN]
    return build_table(["Feature", "Missing", "5%", "Median", "95%"], rows)


def build_week_report(week_name, target, session_names, window, columns):
    """Report of the features of one week. columns: result of `join_window`."""
    lines = [
        "# Features of " + target + ", week of " + week_name, "",
        "Written by `scripts/run_week.py`. Do not edit by hand. No label is used here.", "",
        "Sessions: " + ", ".join(session_names) + ", " + "-".join(window) + " in New York.",
        "The names are explained in `reports/phase6_features.md`.", "",
    ]
    return "\n".join(lines + build_table_lines(columns)).rstrip() + "\n"


def build_report(config, columns_by_session):
    """The whole report of the prototype week, in Markdown."""
    window = config["report_window"]
    columns = join_window(columns_by_session, config["report_sessions"], window)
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
    lines += build_table_lines(columns)
    return "\n".join(lines).rstrip() + "\n"
