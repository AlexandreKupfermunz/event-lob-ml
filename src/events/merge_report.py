"""Writes the report of the merge as Markdown text."""

import dataclasses

from src.events.merge_checks import PROBLEM_NAMES

PROBLEM_LABELS = {
    "wrong_row_count": "Missing or extra rows",
    "time_goes_back": "ts_recv goes back",
    "different_from_source": "Rows different from the mbo files",
    "future_pointers": "Pointers to the future",
    "old_pointers": "Pointers too old",
    "distance_errors": "Distance of new orders different from phase 3",
}


@dataclasses.dataclass
class SessionSummary:
    """The numbers of one session. It does not keep the data in memory."""

    session_date: str
    rows_by_symbol: dict
    snapshot_rows: int
    checks: object
    megabytes: float


def format_row(label, values):
    """One line of a Markdown table. Whole numbers get thousands separators."""
    cells = [label]
    for value in values:
        if isinstance(value, int):
            cells.append("{:,}".format(value))
        else:
            cells.append(str(value))
    return "| " + " | ".join(cells) + " |"


def build_line(label, values):
    """One line with the total of the week in the last column."""
    return format_row(label, values + [sum(values)])


def build_count_lines(summaries):
    """Table 1: what is in the files."""
    lines = []
    for symbol in summaries[0].rows_by_symbol:
        lines.append(build_line("Rows " + symbol, [item.rows_by_symbol[symbol] for item in summaries]))
    lines.append(build_line("Rows written", [item.checks.row_count for item in summaries]))
    lines.append(build_line("Snapshot rows removed", [item.snapshot_rows for item in summaries]))
    lines.append(build_line("Same ts_recv in both markets", [item.checks.shared_instants for item in summaries]))
    lines.append(build_line("Market changes inside an event",
                            [item.checks.switches_inside_event for item in summaries]))
    for name in summaries[0].checks.rows_without_state:
        lines.append(build_line("Rows with no " + name.upper() + " state yet",
                                [item.checks.rows_without_state[name] for item in summaries]))
    lines.append(build_line("Size (MB)", [round(item.megabytes) for item in summaries]))
    return lines


def build_problem_lines(summaries):
    """Table 2: the checks. Every number must be 0."""
    lines = []
    for name in PROBLEM_NAMES:
        lines.append(build_line(PROBLEM_LABELS[name], [item.checks.problems[name] for item in summaries]))
    return lines


def build_report(symbols, summaries):
    """Builds the full report as text."""
    problem_count = sum(item.checks.problem_count() for item in summaries)
    if problem_count == 0:
        verdict = "**All the checks are OK.**"
    else:
        verdict = "**PROBLEMS: " + str(problem_count) + ". Do not use these files.**"
    header = [
        format_row("", [item.session_date for item in summaries] + ["Total"]),
        "|---|" + "---:|" * (len(summaries) + 1),
    ]
    lines = ["# Merged stream report: " + " + ".join(symbols), ""]
    lines.extend(["Written by `scripts/merge_streams.py`. Do not edit by hand.", "", verdict, ""])
    lines.extend(["## Content", ""] + header + build_count_lines(summaries))
    lines.extend(["", "## Checks on every row (0 expected)", ""] + header + build_problem_lines(summaries))
    return "\n".join(lines) + "\n"
