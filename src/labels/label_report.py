"""Writes the report of phase 5."""

from src.eda.report_text import ALL, build_table, number_text, percent_text
from src.labels.label_run import OPEN_MINUTES


def horizon_text(seconds):
    """60 gives "1 min"."""
    if seconds < 60:
        return str(seconds) + " s"
    return str(seconds // 60) + " min"


def label_groups(results):
    """Windows of the tables: the chosen ones, then the whole session."""
    groups = [(name, [name]) for name in results.config["report_windows"]]
    groups.append((ALL, results.window_names))
    return groups


def build_intro(results):
    """What the report is about."""
    config = results.config
    return [
        "# Phase 5: triple barrier labels",
        "",
        "Written by `scripts/build_labels.py`. Do not edit by hand. The conclusions are in `reports/JOURNAL.md`.",
        "",
        "Sessions: " + ", ".join(results.session_names) + ". Times are in New York.",
        "One decision every " + str(config["decision_interval_seconds"]) + " second. Barrier = width x expected "
        "move. The expected move uses the past only, corrected with the usual shape of the day.",
        "Shape of the day fitted on: " + ", ".join(config["training_sessions"]) + ".",
        "One single week, and a volatile one: these numbers are not general.",
        "",
    ]


def build_calibration(results):
    """Table of the expected moves against the real ones."""
    lines = [
        "## 1. Is the expected move right?", "",
        "Horizon of 1 minute, no overlap. Ratio = real move / expected move (root of the mean square). "
        "1 = right. Above 1 = the barriers are too close.",
        "New sessions = not used to fit the shape of the day. This is the honest check.", "",
    ]
    for market in results.config["markets"]:
        rows = []
        for window_name in results.window_names + [OPEN_MINUTES]:
            row = [window_name]
            for is_training in [False, True]:
                for profile_name in ["without", "with"]:
                    key = (market["name"], is_training, window_name, profile_name)
                    row.append(number_text(results.calibration.ratio(key), 2))
            rows.append(row)
        lines += ["**" + market["name"] + "**", ""]
        lines += build_table(["", "New sessions, no shape", "New sessions, with shape",
                              "Training, no shape", "Training, with shape"], rows)
    return lines


def build_distribution(results):
    """Table of the labels for each width."""
    lines = [
        "## 2. Labels by barrier width", "",
        "Exit move = size of the move until the exit (barrier or end of the horizon). Cost = real spreads + "
        "commission. In ticks, means.",
        "Break-even = share of right directions needed if every decision is traded until its exit. It supposes "
        "that being right does not depend on the size of the move.",
        "Narrow = barrier smaller than 2 costs: a won trade gives less than 1 cost.", "",
    ]
    for market in results.config["markets"]:
        for group_name, window_names in label_groups(results):
            rows = []
            for horizon in market["horizons_seconds"]:
                for multiple in results.config["barrier_multiples"]:
                    means = results.labels.select(market["name"], results.session_names, window_names,
                                                  horizon, multiple)
                    rows.append([
                        horizon_text(horizon), str(multiple), percent_text(means["up"]),
                        percent_text(means["down"]), percent_text(means["neither"]),
                        number_text(means["barrier"], 1), number_text(means["exit_move"], 1),
                        number_text(means["cost"], 1), percent_text(means["narrow"]),
                        percent_text(means["break_even"]),
                    ])
            lines += ["**" + market["name"] + ", " + group_name + "**", ""]
            lines += build_table(["Horizon", "Width", "Up", "Down", "Neither", "Barrier", "Exit move",
                                  "Cost", "Narrow", "Break-even"], rows)
    return lines


def build_stability(results, groups, title):
    """Share of up and down labels for each group of sessions. groups: name -> sessions."""
    middle = results.config["barrier_multiples"][len(results.config["barrier_multiples"]) // 2]
    lines = [title, "",
             "Up / down / neither, whole session, width " + str(middle) + ".", ""]
    for market in results.config["markets"]:
        rows = []
        for horizon in market["horizons_seconds"]:
            row = [horizon_text(horizon)]
            for session_names in groups.values():
                means = results.labels.select(market["name"], session_names, results.window_names, horizon, middle)
                row.append(" / ".join(percent_text(means[name], 0) for name in ["up", "down", "neither"]))
            rows.append(row)
        lines += ["**" + market["name"] + "**", ""]
        lines += build_table(["Horizon"] + list(groups), rows)
    return lines


def build_sessions(results):
    """One column per session."""
    groups = {name: [name] for name in results.session_names}
    return build_stability(results, groups, "## 3. Stability between the sessions")


def build_counts(results):
    """Number of decisions, and how many are really different."""
    first_width = results.config["barrier_multiples"][0]
    rows = []
    for market in results.config["markets"]:
        for horizon in market["horizons_seconds"]:
            means = results.labels.select(market["name"], results.session_names, results.window_names,
                                          horizon, first_width)
            independent = means["rows"] * results.config["decision_interval_seconds"] / horizon
            dropped = results.dropped[(market["name"], horizon)]
            rows.append([
                market["name"] + ", " + horizon_text(horizon), number_text(means["rows"], 0),
                number_text(independent, 0), number_text(dropped[0], 0), number_text(dropped[1], 0),
            ])
    lines = ["## 4. Number of labels", "",
             "Two decisions 1 second apart have almost the same label. Without overlap = number of windows that "
             "share no time: only this number counts for a statistical test.", ""]
    return lines + build_table(["", "Decisions", "Without overlap", "Dropped, no quote", "Dropped, past too short"], rows)


def build_report(results):
    """The whole report, in Markdown."""
    lines = build_intro(results)
    lines += build_calibration(results)
    lines += build_distribution(results)
    lines += build_sessions(results)
    lines += build_counts(results)
    return "\n".join(lines).rstrip() + "\n"
