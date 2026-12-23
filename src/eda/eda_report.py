"""Writes the phase 4 report as Markdown text."""

import numpy as np

from src.eda.book_stats import LARGEST_SPREAD
from src.eda.eda_run import commission_in_ticks
from src.eda.histograms import histogram_mean, histogram_quantile, log_bin_centers
from src.eda.message_stats import LARGEST_SIZE, SIZE_KINDS
from src.eda.move_stats import break_even_rate
from src.eda.order_report import order_section
from src.eda.report_text import (ALL, build_table, duration_text, minute_text, minutes_of_window, number_text,
                                 percent_text, pool, window_groups)
from src.eda.return_stats import autocorrelation, correlation, excess_kurtosis, join_sessions
from src.eda.sweep_report import sweep_section
from src.normalization.mbo_schema import ACTION_NAMES

SIZE_VALUES = np.arange(LARGEST_SIZE + 1)
SPREAD_VALUES = np.arange(LARGEST_SPREAD + 1)
BUSIEST_MINUTES = 10


def action_section(results):
    """Table: share of each action."""
    groups = window_groups(results)
    lines = ["### Messages by action", "",
             "T = trade, F = fill of an order, N = no action. Only A, C and M are decisions about an order.", ""]
    for market, name in enumerate(results.market_names):
        counts = [pool(results.messages.actions, market, places) for _, places in groups]
        rows = [["Messages"] + [int(np.sum(item)) for item in counts]]
        for code, action in enumerate(ACTION_NAMES):
            if action != "R":
                rows.append([action] + [percent_text(item[code] / np.sum(item)) for item in counts])
        lines.extend(["**" + name + "**", ""] + build_table([""] + [group for group, _ in groups], rows))
    outside = [int(np.sum(results.messages.actions[:, market, -1])) for market in range(len(results.market_names))]
    lines.extend(["Not in these tables: messages before the open or after the close ("
                  + ", ".join(name + " {:,}".format(count) for name, count in zip(results.market_names, outside))
                  + ").", ""])
    return lines


def size_section(results):
    """Table: size of the new orders and of the trades."""
    labels = {"A": "new orders", "T": "trades"}
    every_window = list(range(len(results.window_names)))
    headers = ["Contracts", "Count", "Size 1", "Median", "90%", "99%", "99.9%", "Mean"]
    rows = []
    for market, name in enumerate(results.market_names):
        for place, action in enumerate(SIZE_KINDS):
            counts = pool(results.messages.sizes, market, every_window)[place]
            row = [name + " " + labels[action], int(np.sum(counts)), percent_text(counts[1] / np.sum(counts))]
            for level in [0.5, 0.9, 0.99, 0.999]:
                row.append(number_text(histogram_quantile(counts, SIZE_VALUES, level), 0))
            row.append(number_text(histogram_mean(counts, SIZE_VALUES), 2))
            rows.append(row)
    note = ("One T message = one price of one aggressive order. A large order that crosses 3 prices gives "
            "3 trades here. Whole aggressive orders are measured in the part about sweeps.")
    return ["### Sizes", ""] + build_table(headers, rows) + [note, ""]


def gap_section(results):
    """Table: time between two events, and duration of one model context."""
    centers = log_bin_centers()
    headers = ["", "Same ns", "10%", "Median", "90%", "99%"]
    lines = ["### Time between two events of the same market", "", "On `ts_recv`.", ""]
    for market, name in enumerate(results.market_names):
        rows = []
        for group, places in window_groups(results):
            counts = pool(results.messages.event_gaps, market, places)
            row = [group, percent_text(counts[0] / np.sum(counts))]
            for level in [0.1, 0.5, 0.9, 0.99]:
                row.append(duration_text(histogram_quantile(counts, centers, level)))
            rows.append(row)
        lines.extend(["**" + name + "**", ""] + build_table(headers, rows))
    context = str(results.config["context_messages"])
    rows = []
    for group, places in window_groups(results):
        counts = np.sum(results.messages.context_spans[:, places], axis=(0, 1))
        row = [group]
        for level in [0.1, 0.5, 0.9]:
            row.append(duration_text(histogram_quantile(counts, centers, level)))
        rows.append(row)
    lines.extend(["### How long do " + context + " messages of the merged stream last?", ""])
    return lines + build_table(["", "10%", "Median", "90%"], rows)


def spread_section(results):
    """Tables: spread by window, then by session."""
    lines = ["### Spread, in ticks, weighted by time", ""]
    headers = ["", "1 tick", "2 ticks", "3 ticks", "More", "Median", "99%", "Mean"]
    for market, name in enumerate(results.market_names):
        rows = []
        for group, places in window_groups(results):
            times = pool(results.book.spread_time, market, places)
            total = np.sum(times)
            rows.append([group, percent_text(times[1] / total), percent_text(times[2] / total),
                         percent_text(times[3] / total), percent_text(np.sum(times[4:]) / total),
                         number_text(histogram_quantile(times, SPREAD_VALUES, 0.5), 0),
                         number_text(histogram_quantile(times, SPREAD_VALUES, 0.99), 0),
                         number_text(histogram_mean(times, SPREAD_VALUES), 2)])
        lines.extend(["**" + name + "**", ""] + build_table(headers, rows))
    rows = []
    for market, name in enumerate(results.market_names):
        row = [name]
        for session in range(len(results.session_names)):
            times = np.sum(results.book.spread_time[session, market], axis=0)
            row.append(number_text(histogram_mean(times, SPREAD_VALUES), 2))
        rows.append(row)
    lines.extend(["Mean spread of each session:", ""] + build_table([""] + results.session_names, rows))
    seconds = np.sum(results.book.invalid_time, axis=(0, 2)) / 1e9
    lines.extend(["Time without a valid quote (pause or empty side), in seconds: "
                  + ", ".join(name + " " + number_text(value, 1)
                              for name, value in zip(results.market_names, seconds)) + ".", ""])
    return lines


def depth_section(results):
    """Table: the visible levels during the focus window and during the whole session."""
    lines = ["### Depth of the 10 levels, weighted by time", "",
             "Mean of the bid and ask sides. Distance = ticks from the best price of the same side.", ""]
    focus = results.config["focus_window"]
    groups = [(focus, [results.window_names.index(focus)]), window_groups(results)[-1]]
    headers = ["Level"]
    for group, _ in groups:
        headers.extend(["Distance " + group, "Contracts " + group, "Orders " + group])
    for market, name in enumerate(results.market_names):
        means = [results.book.level_means(market, places) for _, places in groups]
        rows = []
        for level in range(results.config["depth"]):
            row = [str(level)]
            for mean in means:
                row.extend([number_text(mean[field, level], 1) for field in range(3)])
            rows.append(row)
        lines.extend(["**" + name + "**", ""] + build_table(headers, rows))
    return lines


def return_section(results):
    """Tables: tails and memory of the returns, and correlation NQ / ES."""
    sessions = range(len(results.session_names))
    headers = ["", "Returns", "Standard deviation (bp)", "Excess kurtosis",
               "Autocorrelation", "Autocorrelation of the size"]
    lines = ["### Returns of the mid price", "",
             "Whole sessions. The size of a return is its absolute value.", ""]
    joined = {}
    for market, name in enumerate(results.market_names):
        rows = []
        for step in results.config["return_steps_seconds"]:
            returns = join_sessions([results.returns[(session, market, step)] for session in sessions])
            joined[(market, step)] = returns
            rows.append([str(step) + " s", int(np.count_nonzero(np.isfinite(returns))),
                         number_text(np.nanstd(returns), 2), number_text(excess_kurtosis(returns), 1),
                         number_text(autocorrelation(returns), 3),
                         number_text(autocorrelation(np.abs(returns)), 3)])
        lines.extend(["**" + name + "**", ""] + build_table(headers, rows))
    rows = []
    for step in results.config["return_steps_seconds"]:
        row = [str(step) + " s"]
        for session in sessions:
            row.append(number_text(correlation(results.returns[(session, 0, step)],
                                               results.returns[(session, 1, step)]), 3))
        row.append(number_text(correlation(joined[(0, step)], joined[(1, step)]), 3))
        rows.append(row)
    title = "Correlation of " + " and ".join(results.market_names) + " in the SAME window (not a prediction):"
    return lines + [title, ""] + build_table([""] + results.session_names + [ALL], rows)


def horizon_text(seconds):
    """60 gives 1 min."""
    if seconds < 60:
        return str(seconds) + " s"
    return str(seconds // 60) + " min"


def move_groups(results):
    """The focus window, the rest of the session, then each window and all of them."""
    focus = results.config["focus_window"]
    focus_place = results.window_names.index(focus)
    others = [place for place in range(len(results.window_names)) if place != focus_place]
    return [("All except " + focus, others)] + window_groups(results)


def move_section(results):
    """Tables: moves against costs."""
    lines = ["## 2. Moves and costs", "",
             "Move = absolute change of the mid price. Cost = taker round trip with the real spread of each "
             "moment (half at the entry, half at the exit) + the commission. In ticks.",
             "Break-even = share of right directions needed if every window is traded. "
             "Range = lowest and highest session.",
             "Move above cost = share of the windows where even a perfect forecast would pay its cost.", ""]
    sessions = list(range(len(results.session_names)))
    headers = ["", "Windows", "Median move", "Mean move", "Median cost", "Mean cost",
               "Move above cost", "Break-even", "Range"]
    for market, name in enumerate(results.market_names):
        commission = commission_in_ticks(results.config["markets"][market])
        lines.extend(["### " + name + " (commission: " + number_text(commission, 1) + " tick)", ""])
        for horizon in results.config["horizons_seconds"]:
            rows = []
            for group, places in move_groups(results):
                moves, costs = results.moves.select(market, places, horizon, sessions)
                if len(moves) == 0:
                    continue
                rates = []
                for session in sessions:
                    rates.append(break_even_rate(*results.moves.select(market, places, horizon, [session])))
                rows.append([group, len(moves), number_text(np.median(moves), 1), number_text(np.mean(moves), 1),
                             number_text(np.median(costs), 1), number_text(np.mean(costs), 1),
                             percent_text(np.mean(moves > costs)), percent_text(break_even_rate(moves, costs)),
                             percent_text(np.nanmin(rates)) + " to " + percent_text(np.nanmax(rates))])
            lines.extend(["**" + horizon_text(horizon) + "** (skipped, no valid quote: "
                          + str(results.moves.missing_count(market, horizon)) + ")", ""])
            lines.extend(build_table(headers, rows))
    return lines


def activity_section(results):
    """Tables: activity by window, and the most volatile minutes."""
    lines = ["## 3. Activity during the day", "",
             "Median over all the minutes of all the sessions. Volatility of one minute = root of the sum "
             "of the squared moves of " + str(results.config["volatility_step_seconds"]) + " s.", ""]
    headers = ["", "Messages per minute", "Contracts per minute", "Volatility (bp)"]
    for market, name in enumerate(results.market_names):
        rows = []
        for place, window in enumerate(results.window_names):
            first, last = minutes_of_window(results, place)
            rows.append([window,
                         number_text(np.median(results.messages.minute_messages[:, market, first:last]), 0),
                         number_text(np.median(results.messages.minute_volumes[:, market, first:last]), 0),
                         number_text(np.nanmedian(results.volatility[:, market, first:last]), 2)])
        lines.extend(["**" + name + "**", ""] + build_table(headers, rows))
    medians, maxima = results.volatility_by_minute()
    busiest = np.argsort(-medians[0])[:BUSIEST_MINUTES]
    rows = []
    for minute in busiest:
        row = [minute_text(int(minute))]
        for market in range(len(results.market_names)):
            row.extend([number_text(medians[market, minute], 1), number_text(maxima[market, minute], 1)])
        rows.append(row)
    headers = ["Minute (New York)"]
    for name in results.market_names:
        headers.extend([name + " median (bp)", name + " highest session (bp)"])
    lines.extend(["The most volatile minutes of " + results.market_names[0]
                  + ", by the median of the sessions:", ""])
    return lines + build_table(headers, rows)


def build_report(results, figure_names):
    """Builds the full report as text."""
    lines = ["# Phase 4: exploratory statistics", "",
             "Written by `scripts/run_eda.py`. Do not edit by hand. The conclusions are in `reports/JOURNAL.md`.", "",
             "Sessions: " + ", ".join(results.session_names) + ". Times are in New York.",
             "One single week, and a volatile one: these numbers are not general.", "",
             "The lead-lag is not measured: see the journal (2026-12-22).", "", "## 1. Description", ""]
    for section in [action_section, size_section, gap_section, spread_section, depth_section, return_section]:
        lines.extend(section(results))
    lines.extend(move_section(results))
    lines.extend(["![Moves and costs](figures/" + figure_names["moves"] + ")", ""])
    lines.extend(activity_section(results))
    lines.extend(["![Activity](figures/" + figure_names["activity"] + ")", ""])
    lines.extend(order_section(results))
    lines.extend(["![Time at one price](figures/" + figure_names["stays"] + ")", ""])
    lines.extend(sweep_section(results))
    return "\n".join(lines)
