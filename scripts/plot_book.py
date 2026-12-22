"""Phase 3 figure: the L3 book around a macro number.

Usage:
    uv run python scripts/plot_book.py configs/book/nq_nfp_figure.yaml

The book needs all the sessions before the date, so this replays them first (2 to 3 minutes).
"""

import datetime
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.book import depth_window, messages  # noqa: E402
from src.book.replay import BookReplay  # noqa: E402
from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND, NEW_YORK  # noqa: E402

BID_COLOR = "#257de0"
ASK_COLOR = "#f47230"
TEXT_COLOR = "#191919"
SECONDARY_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_event_time(config):
    """Converts the New York time of the config to UTC nanoseconds."""
    local_time = datetime.datetime.fromisoformat(config["event_time_new_york"])
    local_time = local_time.replace(tzinfo=NEW_YORK)
    return int(local_time.timestamp()) * NANOSECONDS_PER_SECOND


def replay_window(config, event_ns):
    """Replays the sessions up to the date, and samples the book around the event."""
    start_ns = event_ns - config["seconds_before"] * NANOSECONDS_PER_SECOND
    end_ns = event_ns + config["seconds_after"] * NANOSECONDS_PER_SECOND
    window = depth_window.DepthWindowObserver(start_ns, end_ns, config["step_milliseconds"] * 1_000_000)
    replay = BookReplay(config["depth"], config["block_rows"])
    for session_path in sorted((PROJECT_ROOT / config["input_dir"]).glob("*.parquet")):
        metadata = messages.read_session_metadata(session_path)
        if metadata["session_date"] > config["session_date"]:
            break
        print("Replay", metadata["session_date"], flush=True)
        if metadata["session_date"] == config["session_date"]:
            replay.run_session(session_path, [window])
        else:
            replay.run_session(session_path, [])
    return window


def make_color_map(color):
    """White for an empty price, then darker and darker."""
    return matplotlib.colors.LinearSegmentedColormap.from_list("depth", ["#ffffff", color, "#101820"])


def style_axis(axis):
    """Light frame and readable text."""
    for name in ["top", "right"]:
        axis.spines[name].set_visible(False)
    for name in ["left", "bottom"]:
        axis.spines[name].set_color(GRID_COLOR)
    axis.tick_params(colors=SECONDARY_COLOR, labelsize=9)


def draw_depth_map(axis, window, seconds, bids, asks, config):
    """Top panel: contracts waiting at each price. Returns the two images for the scales."""
    middle = (bids + asks) / 2
    margin = config["price_margin_ticks"]
    lowest = int(np.nanmin(middle)) - margin
    highest = int(np.nanmax(middle)) + margin
    step = config["step_milliseconds"] / 1000
    tick_size = config["tick_size"]
    extent = [seconds[0], seconds[-1] + step, (lowest - 0.5) * tick_size, (highest + 0.5) * tick_size]
    images = []
    sides = [(window.bid_depths, BID_COLOR), (window.ask_depths, ASK_COLOR)]
    for depths, color in sides:
        grid = depth_window.build_grid(depths, lowest, highest)
        grid = np.ma.masked_equal(grid, 0)
        images.append(axis.imshow(
            grid, origin="lower", aspect="auto", extent=extent, interpolation="nearest",
            cmap=make_color_map(color), vmin=0, vmax=config["color_max_contracts"],
        ))
    axis.set_ylabel("Price (points)", color=SECONDARY_COLOR)
    return images


def draw_line_panel(axis, seconds, series, label):
    """A small panel with one or two lines, named at the end of each line."""
    for name, values, color in series:
        axis.step(seconds, values, where="post", color=color, linewidth=1.5, label=name)
    axis.set_ylabel(label, color=SECONDARY_COLOR)
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    if len(series) > 1:
        axis.legend(frameon=False, fontsize=9, loc="upper left", ncols=2, labelcolor=TEXT_COLOR)


def draw_figure(window, event_ns, config):
    """Builds the figure and saves it."""
    times = np.array(window.sample_times[:len(window.bid_depths)])
    seconds = (times - event_ns) / NANOSECONDS_PER_SECOND
    bids = depth_window.best_prices(window.bid_depths, True)
    asks = depth_window.best_prices(window.ask_depths, False)
    near = config["near_ticks"]
    bid_depth = depth_window.depth_near_best(window.bid_depths, bids, near, True)
    ask_depth = depth_window.depth_near_best(window.ask_depths, asks, near, False)

    figure, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained",
                                gridspec_kw={"height_ratios": [4, 1.2, 1.2]})
    images = draw_depth_map(axes[0], window, seconds, bids, asks, config)
    draw_line_panel(axes[1], seconds, [("Bids", bid_depth, BID_COLOR), ("Asks", ask_depth, ASK_COLOR)],
                    "Contracts within\n" + str(near) + " ticks of best")
    draw_line_panel(axes[2], seconds, [("Spread", asks - bids, TEXT_COLOR)], "Spread (ticks)")
    axes[2].set_xlabel("Seconds from " + config["event_name"], color=SECONDARY_COLOR)
    for axis in axes:
        style_axis(axis)
        axis.axvline(0, color=TEXT_COLOR, linewidth=1, linestyle="--")
    for image, name in zip(images, ["Bids", "Asks"]):
        bar = figure.colorbar(image, ax=axes[0], pad=0.01, fraction=0.03, extend="max")
        bar.set_ticks(range(0, config["color_max_contracts"] + 1, 5))
        bar.set_label(name + " (contracts at the price)", color=SECONDARY_COLOR, fontsize=9)
        bar.ax.tick_params(colors=SECONDARY_COLOR, labelsize=8)
        bar.outline.set_visible(False)
    axes[0].set_title(config["title"], loc="left", color=TEXT_COLOR, fontsize=13)

    output_path = PROJECT_ROOT / config["output_path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    before = seconds < -1
    print("Median depth within", near, "ticks, more than 1 s before:",
          np.median(bid_depth[before]), "bids,", np.median(ask_depth[before]), "asks")
    print("Lowest depth:", bid_depth.min(), "bids,", ask_depth.min(), "asks")
    print("Largest spread:", np.max(asks - bids), "ticks")
    print("Figure:", output_path)


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config = load_yaml(sys.argv[1])
    event_ns = read_event_time(config)
    window = replay_window(config, event_ns)
    draw_figure(window, event_ns, config)


if __name__ == "__main__":
    main()
