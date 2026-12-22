"""Section of the phase 4 report about the aggressive orders and the sweeps."""

import numpy as np

from src.eda.histograms import histogram_quantile
from src.eda.message_stats import LARGEST_SIZE
from src.eda.order_report import share
from src.eda.report_text import build_table, minutes_of_window, number_text, window_groups
from src.eda.sweep_stats import LEVEL_NAMES

SIZE_VALUES = np.arange(LARGEST_SIZE + 1)


def window_minutes(results):
    """Length of each window, in minutes, for one session."""
    lengths = []
    for place in range(len(results.window_names)):
        first, last = minutes_of_window(results, place)
        lengths.append(last - first)
    return np.array(lengths)


def size_texts(sizes):
    """Median, 90% and 99% of a histogram of sizes."""
    return [number_text(histogram_quantile(sizes, SIZE_VALUES, level), 0) for level in [0.5, 0.9, 0.99]]


def frequency_table(results, market):
    """Frequency and size of the sweeps for each part of the day."""
    sizes = np.sum(results.sweeps.sizes[:, market], axis=0)
    contracts = np.sum(results.sweeps.contracts[:, market], axis=0)
    minutes = window_minutes(results) * len(results.session_names)
    headers = ["", "Aggressive orders", "Per minute", "Sweeps", "Per minute", "Share of the orders",
               "Share of the contracts", "Median size", "90%", "99%"]
    rows = []
    for name, places in window_groups(results):
        order_count = int(np.sum(sizes[places]))
        sweep_sizes = np.sum(sizes[places][:, 1:], axis=(0, 1))
        sweep_count = int(np.sum(sweep_sizes))
        length = np.sum(minutes[places])
        rows.append([name, order_count, number_text(order_count / length, 1), sweep_count,
                     number_text(sweep_count / length, 2), share(sweep_count, order_count),
                     share(np.sum(contracts[places][:, 1:]), np.sum(contracts[places]))] + size_texts(sweep_sizes))
    return build_table(headers, rows)


def level_table(results, market):
    """Orders by number of prices, whole session."""
    sizes = np.sum(results.sweeps.sizes[:, market], axis=(0, 1))
    contracts = np.sum(results.sweeps.contracts[:, market], axis=(0, 1))
    spans = np.sum(results.sweeps.span_ticks[:, market], axis=(0, 1))
    counts = np.sum(sizes, axis=1)
    headers = ["Prices", "Aggressive orders", "Share of the orders", "Share of the contracts",
               "Median size", "90%", "99%", "Mean distance crossed (ticks)"]
    rows = []
    for place, name in enumerate(LEVEL_NAMES):
        rows.append([name, int(counts[place]), share(counts[place], np.sum(counts)),
                     share(contracts[place], np.sum(contracts))] + size_texts(sizes[place])
                    + [number_text(spans[place] / max(counts[place], 1), 1)])
    return build_table(headers, rows)


def follower_table(results):
    """Orders that come after the first one in the same event, auctions and extremes."""
    sweeps = results.sweeps
    rows = []
    for market, name in enumerate(results.market_names):
        followers = int(np.sum(sweeps.followers[:, market]))
        rows.append([name, followers, int(np.sum(sweeps.follower_contracts[:, market])),
                     share(np.sum(sweeps.older_followers[:, market]), followers),
                     int(np.sum(sweeps.auction_contracts[:, market])),
                     int(np.sum(sweeps.repeated_orders[:, market])),
                     int(np.max(sweeps.most_levels[:, market])), int(np.max(sweeps.widest_span[:, market]))])
    headers = ["", "Followers", "Contracts of the followers", "Older order_id than the first order",
               "Contracts in auctions", "Same order in another event", "Most prices in one order",
               "Largest distance crossed (ticks)"]
    return build_table(headers, rows)


def sweep_section(results):
    """Everything about the aggressive orders."""
    lines = ["## 5. Aggressive orders and sweeps", "",
             "Aggressive order = the T messages with the same event and the same order_id (the one of the aggressor). "
             "Sweep = an aggressive order filled at 2 prices or more.",
             "A trader can split one decision into several orders: this counts orders, not decisions.", ""]
    for market, name in enumerate(results.market_names):
        lines.extend(["**" + name + "**", ""] + frequency_table(results, market) + level_table(results, market))
    lines.extend(["### Followers and special cases", "",
                  "Follower = another aggressive order in the same event, after the first one. It is not in the tables "
                  "above. Probably a stop order started by the first order: its order_id is almost always older. "
                  "This is not proven.", ""])
    return lines + follower_table(results)
