"""Writes the checks of the book as a Markdown report."""

from src.normalization.quality_report import format_header, format_new_york_time, format_row, with_total

COUNT_ROWS = [
    ("CME events", "events"),
    ("Impossible messages (unknown order, negative size...)", "impossible_messages"),
    ("Depth change different from the volumes", "depth_errors"),
    ("Trades with an aggressor", "trades"),
    ("Trades at a price better than the best price", "trades_better_than_best"),
    ("Trades with an order that arrived in the same event", "trades_with_moved_order"),
    ("Filled resting orders", "filled_orders"),
    ("Fills that do not fit the book", "impossible_fills"),
    ("Fills larger than the visible size (icebergs)", "fills_larger_than_visible"),
    ("FIFO tests (orders ahead of the last fill)", "queue_tests"),
    ("skipped, cancelled by CME (self-match prevention)", "skipped_self_match"),
    ("Events that reload 2 icebergs or more at one price", "double_reloads"),
    ("FIFO errors after such an event (known limit)", "queue_errors_after_double_reload"),
    ("**FIFO errors without explanation**", "queue_errors"),
]


class SessionResult:
    """Everything the report needs about one session."""

    def __init__(self, metadata, checks, ofi_results):
        self.session_date = metadata["session_date"]
        self.open_ns = metadata["open_ns"]
        self.close_ns = metadata["close_ns"]
        self.checks = checks
        self.ofi_results = ofi_results

    def problems(self):
        """Lists the failed checks."""
        return self.checks.problems(self.open_ns, self.close_ns)


def build_verdict_lines(results):
    """One line per session."""
    lines = ["## Verdict", ""]
    for result in results:
        failed = result.problems()
        if len(failed) == 0:
            verdict = "OK"
        else:
            verdict = "PROBLEM, " + ", ".join(failed)
        lines.append("- " + result.session_date + ": " + verdict)
    return lines


def build_snapshot_lines(results):
    """Table 1: our book against the daily snapshots."""
    lines = ["## Equality with the 00:00 UTC snapshots", ""]
    lines.append("Every price level, every order, every size, in queue order.")
    lines.append("Old place: same orders and sizes, but the snapshot left an iceberg at its place from")
    lines.append("before its reload. The fills prove that it went to the back. We keep our queue.")
    lines.append("")
    lines.extend(format_header("Time (New York)", ["Orders", "Levels", "Different levels", "Old place"]))
    for result in results:
        for ts_ns, orders, levels, different, old_place in result.checks.snapshots:
            lines.append(format_row(format_new_york_time(ts_ns), [orders, levels, different, old_place]))
    return lines


def build_count_lines(results):
    """Table 2: the counters."""
    columns = [result.session_date for result in results] + ["Total"]
    lines = ["## Messages, trades and queues", ""]
    lines.extend(format_header("", columns))
    for label, name in COUNT_ROWS:
        values = with_total([result.checks.counts[name] for result in results])
        lines.append(format_row(label, values))
    return lines


def describe_period(period, result):
    """Says why a book is crossed."""
    if period.start_ns < result.open_ns:
        return "before the open"
    elif period.start_ns >= result.close_ns:
        return "after the close"
    elif period.normal_trades == 0 and period.ended_by_auction:
        return "pause, ended by an auction"
    else:
        return "NOT EXPLAINED"


def build_crossed_lines(results):
    """Table 3: every crossed period."""
    lines = ["## Crossed book", ""]
    lines.append("Crossed: best bid at or above best ask, after the end of an event.")
    lines.append("Trades: trades with an aggressor while the book is crossed. 0 is expected.")
    lines.append("")
    lines.extend(format_header("Start (New York)", ["Seconds", "Events", "Trades", "Reason"]))
    for result in results:
        for period in result.checks.crossed_periods:
            if period.end_ns is None:
                duration = "until the end"
            else:
                duration = str(round((period.end_ns - period.start_ns) / 1e9, 1))
            values = [duration, period.event_count, period.normal_trades, describe_period(period, result)]
            lines.append(format_row(format_new_york_time(period.start_ns), values))
    return lines


def build_ofi_lines(results, window_seconds):
    """Table 4: the OFI and the mid price."""
    lines = ["## OFI and mid price, 9:30 to 16:00 ET", ""]
    lines.append("R2 of a linear regression, windows of " + str(window_seconds) + " seconds.")
    lines.append("Same window: a check of the OFI, not a prediction. Next window: what could predict.")
    lines.append("")
    lines.extend(format_header("Session", ["Windows", "R2 same window", "R2 next window"]))
    for result in results:
        same, following, window_count = result.ofi_results
        values = [window_count, "{:.3f}".format(same), "{:.4f}".format(following)]
        lines.append(format_row(result.session_date, values))
    return lines


def build_report(symbol, results, window_seconds):
    """Builds the full report as text."""
    lines = ["# Phase 3 book report: " + symbol, ""]
    lines.append("Written by `scripts/build_book.py`. Do not edit by hand.")
    sections = [
        build_verdict_lines(results),
        build_snapshot_lines(results),
        build_count_lines(results),
        build_crossed_lines(results),
        build_ofi_lines(results, window_seconds),
    ]
    for section in sections:
        lines.append("")
        lines.extend(section)
    return "\n".join(lines) + "\n"
