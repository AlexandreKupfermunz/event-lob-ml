"""Samples the full book at regular times inside a short window, for a figure."""

import numpy as np


class DepthWindowObserver:
    """Keeps the depth per price, every `step_ns`, between two times.

    A sample is the book after the last event received BEFORE the sample time. So a sample
    never contains something that was not known yet.
    """

    def __init__(self, start_ns, end_ns, step_ns):
        self.sample_times = list(range(start_ns, end_ns, step_ns))
        self.next_sample = 0
        self.bid_depths = []         # one {price: contracts} per sample
        self.ask_depths = []
        self.trades = []             # (ts_ns, price, size, aggressor side)
        self.start_ns = start_ns
        self.end_ns = end_ns

    def before_event(self, book, event):
        """Takes all the samples that come before this event."""
        event_ns = event[-1].ts_ns
        while self.next_sample < len(self.sample_times) and self.sample_times[self.next_sample] <= event_ns:
            self.bid_depths.append(self._copy_depth(book.bids))
            self.ask_depths.append(self._copy_depth(book.asks))
            self.next_sample += 1
        for message in event:
            if message.action == "T" and self.start_ns <= message.ts_ns < self.end_ns:
                self.trades.append((message.ts_ns, message.price, message.size, message.side))

    def after_event(self, book, event, flow):
        """Nothing to do: the samples are taken before the events."""

    def _copy_depth(self, book_side):
        """Copies the contracts per price of one side."""
        depth = {}
        for price, level in book_side.levels.items():
            depth[price] = level.total_size
        return depth

    def finish(self):
        """Nothing to close."""


def build_grid(depths, lowest_price, highest_price):
    """Turns the samples of one side into a table: one row per price, one column per sample."""
    grid = np.zeros((highest_price - lowest_price + 1, len(depths)))
    for column, depth in enumerate(depths):
        for price, size in depth.items():
            if lowest_price <= price <= highest_price:
                grid[price - lowest_price, column] = size
    return grid


def best_prices(depths, is_bid):
    """Returns the best price of each sample. NaN when the side is empty."""
    result = []
    for depth in depths:
        if len(depth) == 0:
            result.append(np.nan)
        elif is_bid:
            result.append(max(depth))
        else:
            result.append(min(depth))
    return np.array(result, dtype=float)


def depth_near_best(depths, best, distance_ticks, is_bid):
    """Contracts at most `distance_ticks` away from the best price, for each sample."""
    result = []
    for depth, best_price in zip(depths, best):
        total = 0
        for price, size in depth.items():
            if is_bid:
                distance = best_price - price
            else:
                distance = price - best_price
            if distance <= distance_ticks:
                total += size
        result.append(total)
    return np.array(result)
