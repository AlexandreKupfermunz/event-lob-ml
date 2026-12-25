"""Writes the quality counters as a Markdown report."""

import datetime

from src.calendars import cme_sessions

COUNT_ROWS = [
    ("Messages", "messages"),
    ("of which snapshot", "snapshot_messages"),
    ("before the open (18:00 ET)", "before_open"),
    ("after the close (17:00 ET)", "after_close"),
    ("Exact duplicates (A, C, M)", "duplicates"),
    ("Sequence goes back", "sequence_goes_back"),
    ("Size of 0", "zero_sizes"),
    ("Price of 0 or less", "bad_prices"),
    ("Large jumps between trades", "price_jumps"),
    ("Long silences, market open", "long_silences"),
]

VOLUME_ROWS = [
    ("Trade volume (T)", "trade_volume"),
    ("of which auctions", "trade_auction"),
    ("Fills: passive orders", "fill_passive"),
    ("Fills: aggressor already in the book", "fill_resting_aggressor"),
    ("Fills: auctions (both sides)", "fill_auction"),
]


def format_row(label, values):
    """Builds one line of a Markdown table."""
    cells = [label]
    for value in values:
        if isinstance(value, int):
            cells.append("{:,}".format(value))
        else:
            cells.append(str(value))
    return "| " + " | ".join(cells) + " |"


def format_header(first_label, columns):
    """Builds the two header lines of a Markdown table."""
    separator = "|---|" + "---:|" * len(columns)
    return [format_row(first_label, columns), separator]


def with_total(values):
    """Adds the total at the end of a list of numbers."""
    return values + [sum(values)]


def format_new_york_time(ts_ns):
    """Shows a UTC timestamp as New York time, to the second."""
    seconds = ts_ns // cme_sessions.NANOSECONDS_PER_SECOND
    local_time = datetime.datetime.fromtimestamp(seconds, tz=cme_sessions.NEW_YORK)
    return local_time.strftime("%Y-%m-%d %H:%M:%S")


def build_count_lines(qualities, columns):
    """Table 1: messages and checks."""
    lines = ["## Messages and checks", ""]
    lines.extend(format_header("", columns))
    for label, name in COUNT_ROWS:
        lines.append(format_row(label, with_total([quality.counts[name] for quality in qualities])))
    for action in ["A", "C", "M", "R", "T", "F", "N"]:
        values = with_total([quality.actions[action] for quality in qualities])
        lines.append(format_row("Action " + action, values))
    return lines


def build_volume_lines(qualities, columns):
    """Table 2: volumes, and why F is larger than T."""
    lines = ["## Volumes, in contracts", ""]
    lines.extend(format_header("", columns))
    for label, name in VOLUME_ROWS:
        lines.append(format_row(label, with_total([quality.counts[name] for quality in qualities])))
    lines.append(format_row("Fill volume (F)", with_total([quality.fill_volume() for quality in qualities])))
    unexplained = [quality.unexplained_fill_volume() for quality in qualities]
    lines.append(format_row("**Unexplained fill volume**", with_total(unexplained)))
    return lines


def build_price_lines(qualities):
    """Table 3: price range of the trades."""
    lines = ["## Trade prices, in points", ""]
    lines.extend(format_header("Session", ["Lowest", "Highest"]))
    for quality in qualities:
        if quality.lowest_trade_ticks is None:
            values = ["no trade", "no trade"]
        else:
            values = [str(quality.lowest_trade_ticks * quality.tick_size),
                      str(quality.highest_trade_ticks * quality.tick_size)]
        lines.append(format_row(quality.session.session_date.isoformat(), values))
    return lines


def build_auction_lines(qualities):
    """Table 4: trades without an aggressor."""
    lines = ["## Auctions (trades with side N)", ""]
    lines.extend(format_header("Time (New York)", ["Price", "Contracts"]))
    for quality in qualities:
        for ts_ns, price, size in quality.auctions:
            lines.append(format_row(format_new_york_time(ts_ns), [str(price), size]))
    return lines


def build_hour_lines(qualities, columns):
    """Table 5: messages per hour, New York time."""
    lines = ["## Messages per hour (New York time, snapshots excluded)", ""]
    lines.extend(format_header("Hour", columns))
    hour_count = len(qualities[0].messages_per_hour)
    for hour in range(hour_count):
        label = str((18 + hour) % 24).zfill(2) + ":00"
        values = with_total([quality.messages_per_hour[hour] for quality in qualities])
        lines.append(format_row(label, values))
    return lines


def build_report(symbol, qualities, limits, skipped_rows=0):
    """Builds the full report as text. skipped_rows: messages before the first snapshot that is used."""
    if len(qualities) == 0:
        raise ValueError("No session: the raw file is empty")
    columns = [quality.session.session_date.isoformat() for quality in qualities]
    columns.append("Total")

    lines = ["# Phase 2 quality report: " + symbol, ""]
    lines.append("Written by `scripts/normalize_databento.py`. Do not edit by hand.")
    lines.append("A session is named after its closing day. Files are cut at 17:30 ET.")
    lines.append("Large jump: more than " + str(limits["trade_jump_ticks"]) + " ticks. "
                 + "Long silence: more than " + str(limits["silence_seconds"]) + " seconds.")
    if skipped_rows > 0:
        lines.append("**The Sunday of this week is broken: {:,} messages before Monday 00:00 UTC are ignored.**"
                     .format(skipped_rows))
    lines.extend(["", "## Verdict", ""])
    for quality in qualities:
        failed = quality.problems()
        if len(failed) == 0:
            verdict = "OK"
        else:
            verdict = "PROBLEM, " + ", ".join(failed)
        lines.append("- " + quality.session.session_date.isoformat() + ": " + verdict)

    sections = [
        build_count_lines(qualities, columns),
        build_volume_lines(qualities, columns),
        build_price_lines(qualities),
        build_auction_lines(qualities),
        build_hour_lines(qualities, columns),
    ]
    for section in sections:
        lines.append("")
        lines.extend(section)
    return "\n".join(lines) + "\n"
