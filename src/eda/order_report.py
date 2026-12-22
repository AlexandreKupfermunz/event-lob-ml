"""Section of the phase 4 report about the orders: lives, stays, cancels, modifications."""

import numpy as np

from src.eda.histograms import histogram_quantile, log_bin_centers
from src.eda.order_life import ALIVE, CANCELLED, EXPIRED, FILLED, MOVED, PARTIAL
from src.eda.report_text import ALL, build_table, duration_text, percent_text, window_groups

ONE_MILLISECOND_NS = 1_000_000
DECISIONS = [FILLED, CANCELLED, PARTIAL, MOVED]     # complete durations, without the expired orders


def complete_durations(spans, market):
    """Histogram [window, distance, bin] of the complete durations of one market."""
    return np.sum(spans.durations[:, market][:, :, :, DECISIONS], axis=(0, 3))


def share(part, total):
    """part / total as text."""
    if total == 0:
        return "n/a"
    return percent_text(part / total)


def quantile_text(counts, level):
    """Quantile of a histogram of durations."""
    return duration_text(histogram_quantile(counts, log_bin_centers(), level))


def share_below_one_ms(counts):
    """Share of the durations below 1 ms."""
    return share(np.sum(counts[log_bin_centers() < ONE_MILLISECOND_NS]), np.sum(counts))


def life_row(name, counts):
    """counts: [ending, bin]. Shares of the orders with a complete life."""
    totals = np.sum(counts, axis=1)
    complete = totals[FILLED] + totals[CANCELLED] + totals[PARTIAL]
    cancelled = counts[CANCELLED] + counts[PARTIAL]
    return [name, int(complete), share(totals[CANCELLED] + totals[PARTIAL], complete),
            share(totals[FILLED], complete), quantile_text(cancelled, 0.5), quantile_text(cancelled, 0.9),
            share_below_one_ms(cancelled), quantile_text(counts[FILLED], 0.5)]


def life_tables(results, market):
    """Lives by part of the day, then by distance."""
    counts = np.sum(results.orders.lives.durations[:, market], axis=0)
    headers = ["", "Complete lives", "Cancelled", "Filled", "Median life, cancelled", "90%, cancelled",
               "Cancelled under 1 ms", "Median life, filled"]
    rows = []
    for name, places in window_groups(results):
        rows.append(life_row(name, np.sum(counts[places], axis=(0, 1))))
    lines = build_table(headers, rows)
    rows = []
    for place, name in enumerate(results.orders.distance_names):
        rows.append(life_row(name, np.sum(counts[:, place], axis=0)))
    headers[0] = "Ticks from the best price"
    return lines + build_table(headers, rows)


def stay_table(results, market):
    """Stays by distance."""
    counts = np.sum(results.orders.stays.durations[:, market], axis=(0, 1))
    headers = ["Ticks from the best price", "Complete stays", "Moved", "Cancelled", "Filled",
               "10%", "Median", "90%", "Under 1 ms"]
    rows = []
    for place, name in enumerate(results.orders.distance_names + [ALL]):
        if name == ALL:
            group = np.sum(counts, axis=0)
        else:
            group = counts[place]
        totals = np.sum(group, axis=1)
        durations = np.sum(group[DECISIONS], axis=0)
        complete = np.sum(durations)
        rows.append([name, int(complete), share(totals[MOVED], complete),
                     share(totals[CANCELLED] + totals[PARTIAL], complete), share(totals[FILLED], complete),
                     quantile_text(durations, 0.1), quantile_text(durations, 0.5), quantile_text(durations, 0.9),
                     share_below_one_ms(durations)])
    return build_table(headers, rows)


def stay_matrix(results, market):
    """Median stay for each distance and each part of the day."""
    counts = complete_durations(results.orders.stays, market)
    groups = window_groups(results)
    rows = []
    for place, name in enumerate(results.orders.distance_names):
        row = [name]
        for _, places in groups:
            row.append(quantile_text(np.sum(counts[places, place], axis=0), 0.5))
        rows.append(row)
    return build_table(["Median stay"] + [name for name, _ in groups], rows)


def incomplete_table(results):
    """Orders that are not in the tables of the lives."""
    lives = results.orders.lives
    rows = []
    for market, name in enumerate(results.market_names):
        totals = np.sum(lives.durations[:, market], axis=(0, 1, 2, 4))
        rows.append([name, int(np.sum(lives.without_start[:, market])), int(np.sum(lives.outside_hours[:, market])),
                     int(np.sum(lives.without_distance[:, market])), int(totals[EXPIRED]), int(totals[ALIVE])])
    headers = ["", "Already there at the start", "Added outside the trading hours", "No best price",
               "Expired at the close", "Alive at the end"]
    return build_table(headers, rows)


def modification_table(results):
    """How the M messages are shared between the orders."""
    rows = []
    orders = np.sum(results.orders.modified_orders, axis=0)
    modifications = np.sum(results.orders.modifications, axis=0)
    for place, name in enumerate(results.orders.modification_names):
        row = [name]
        for market in range(len(results.market_names)):
            row.extend([share(orders[market, place], np.sum(orders[market])),
                        share(modifications[market, place], np.sum(modifications[market]))])
        rows.append(row)
    headers = ["M per order"]
    for name in results.market_names:
        headers.extend([name + " orders", name + " M messages"])
    return build_table(headers, rows)


def order_section(results):
    """Everything about the orders."""
    lines = ["## 4. Orders", "",
             "Life = from the A to the C of an order. Stay = time at one price: it ends when the order moves to "
             "another price, is cancelled or is filled. Durations use `ts_event` (clock of CME).",
             "Distance = ticks from the best price of the same side, just before the order arrives. "
             "The part of the day is the one of the start.",
             "Filled = the last fills cover all the size left. Cancelled contains the orders cancelled after a "
             "partial fill. A trader who cancels and sends a new order counts as two orders.", "",
             "### Orders without a complete life", "",
             "They are not in the other tables. CME cancels the day orders just after 17:00: this is not a decision. "
             "The data of the last session stops at 17:00, so its day orders are counted as alive.", ""]
    lines.extend(incomplete_table(results))
    lines.extend(["### Life of the orders", ""])
    for market, name in enumerate(results.market_names):
        lines.extend(["**" + name + "**", ""] + life_tables(results, market))
    lines.extend(["### Time at one price", ""])
    for market, name in enumerate(results.market_names):
        lines.extend(["**" + name + "**", ""] + stay_table(results, market) + stay_matrix(results, market))
    lines.extend(["### Modifications", "", "All the orders of the sessions, complete or not.", ""])
    return lines + modification_table(results)
