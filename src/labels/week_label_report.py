"""Report of the labels of several weeks. Same tables as phase 5, on the training weeks."""

from src.labels.label_report import build_calibration, build_counts, build_distribution, build_stability


def build_intro(config, other_weeks):
    """What the report is about."""
    lines = [
        "# Labels of several weeks, version " + config["version"], "",
        "Written by `scripts/build_week_labels.py`. Do not edit by hand.", "",
        "- Shape of the day fitted on the training weeks: " + ", ".join(config["training_weeks"]) + ".",
    ]
    if len(other_weeks) > 0:
        lines.append("- Labelled with the same shape: " + ", ".join(other_weeks) + ". They are the new sessions of "
                     "table 1, and they are not in the other tables.")
    lines += ["- One decision every " + str(config["decision_interval_seconds"]) + " second. Barrier = width x "
              "expected move. Times are in New York.", ""]
    return lines


def build_report(results, sessions_by_week, other_weeks):
    """The whole report, in Markdown. sessions_by_week: training weeks only."""
    lines = build_intro(results.config, other_weeks)
    lines += build_calibration(results)
    lines += build_distribution(results)
    lines += build_stability(results, sessions_by_week, "## 3. Stability between the weeks")
    lines += build_counts(results)
    return "\n".join(lines).rstrip() + "\n"
