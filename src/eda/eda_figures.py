"""Figures of the phase 4 report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.eda.eda_report import horizon_text, move_groups  # noqa: E402
from src.eda.histograms import log_bin_centers  # noqa: E402
from src.eda.order_report import complete_durations  # noqa: E402
from src.eda.report_text import minute_text  # noqa: E402

MARKET_COLORS = ["#257de0", "#f47230"]
TEXT_COLOR = "#191919"
SECONDARY_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"
DISTANCE_COLORS = ["#7a1fa2", "#0b3c8c", "#257de0", "#2a9d8f", "#d9a400", "#f47230", "#b3261e"]
MARKED_MINUTES = [("8:30", 14 * 60 + 30), ("9:30", 15 * 60 + 30), ("16:00", 22 * 60)]


def style_axis(axis):
    """Light frame, light grid and readable text."""
    for name in ["top", "right"]:
        axis.spines[name].set_visible(False)
    for name in ["left", "bottom"]:
        axis.spines[name].set_color(GRID_COLOR)
    axis.tick_params(colors=SECONDARY_COLOR, labelsize=9)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)


def draw_moves(results, path):
    """Mean move and mean cost for each horizon, one panel per market."""
    horizons = results.config["horizons_seconds"]
    sessions = list(range(len(results.session_names)))
    focus = results.config["focus_window"]
    groups = dict(move_groups(results))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for market, axis in enumerate(axes):
        for group, line_style in [(focus, "-"), ("All except " + focus, "--")]:
            moves = []
            costs = []
            for horizon in horizons:
                move, cost = results.moves.select(market, groups[group], horizon, sessions)
                moves.append(np.mean(move))
                costs.append(np.mean(cost))
            axis.plot(horizons, moves, line_style, marker="o", markersize=6, linewidth=2,
                      color=MARKET_COLORS[market], label="Move, " + group)
            axis.plot(horizons, costs, line_style, linewidth=2, color=SECONDARY_COLOR, label="Cost, " + group)
        style_axis(axis)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(horizons, [horizon_text(horizon) for horizon in horizons])
        axis.minorticks_off()
        axis.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
        axis.set_title(results.market_names[market], loc="left", color=TEXT_COLOR, fontsize=12)
        axis.set_xlabel("Horizon", color=SECONDARY_COLOR)
        axis.legend(frameon=False, fontsize=9, labelcolor=TEXT_COLOR, loc="upper left")
    axes[0].set_ylabel("Mean, in ticks (log scale)", color=SECONDARY_COLOR)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def draw_activity(results, path):
    """Volatility and number of messages for each minute of the session."""
    volatility_medians, _ = results.volatility_by_minute()
    panels = [(volatility_medians, "Volatility of one minute\n(bp, log scale)"),
              (np.median(results.messages.minute_messages, axis=0), "Messages per minute\n(log scale)")]
    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for axis, (values, label) in zip(axes, panels):
        minutes = np.arange(values.shape[1])
        for market, name in enumerate(results.market_names):
            axis.plot(minutes, values[market], linewidth=1.2, color=MARKET_COLORS[market], label=name)
        style_axis(axis)
        axis.set_yscale("log")
        axis.set_ylabel(label, color=SECONDARY_COLOR)
        for _, minute in MARKED_MINUTES:
            axis.axvline(minute, color=SECONDARY_COLOR, linewidth=0.8, linestyle=":")
    for text, minute in MARKED_MINUTES:
        axes[0].annotate(text, (minute, 1), xycoords=("data", "axes fraction"), xytext=(3, 2),
                         textcoords="offset points", fontsize=9, color=SECONDARY_COLOR)
    axes[0].legend(frameon=False, fontsize=10, labelcolor=TEXT_COLOR, loc="upper left")
    ticks = np.arange(0, results.volatility.shape[2] + 1, 120)
    axes[1].set_xticks(ticks, [minute_text(int(minute)) for minute in ticks])
    axes[1].set_xlabel("New York time, median of the " + str(len(results.session_names)) + " sessions",
                       color=SECONDARY_COLOR)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def draw_stays(results, path):
    """Share of the stays that are still in place after some time, one line per distance."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    times_ms = log_bin_centers() / 1e6
    for market, axis in enumerate(axes):
        counts = np.sum(complete_durations(results.orders.stays, market), axis=0)
        for place, name in enumerate(results.orders.distance_names):
            shares = 1 - np.cumsum(counts[place]) / np.sum(counts[place])
            axis.plot(times_ms[1:], shares[1:], linewidth=1.8, color=DISTANCE_COLORS[place], label=name)
        style_axis(axis)
        axis.set_xscale("log")
        axis.set_xlim(1e-2, 1e6)
        axis.set_ylim(0, 1)
        axis.set_xticks([1e-2, 1, 1e2, 1e3, 1e4, 1e6], ["10 us", "1 ms", "100 ms", "1 s", "10 s", "17 min"])
        axis.minorticks_off()
        axis.set_title(results.market_names[market], loc="left", color=TEXT_COLOR, fontsize=12)
        axis.set_xlabel("Time at one price (log scale)", color=SECONDARY_COLOR)
    axes[0].set_ylabel("Share still at this price", color=SECONDARY_COLOR)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT_COLOR, loc="lower left",
                   title="Ticks from the best price")
    figure.savefig(path, dpi=150)
    plt.close(figure)
