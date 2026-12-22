"""Spread and depth, weighted by time: a state that lasts 1 s counts 1000 times more than 1 ms.

Without these weights, the busy moments would hide the calm ones.
"""

import numpy as np
import pyarrow.parquet as pq

LARGEST_SPREAD = 1000                  # ticks, larger spreads are counted as this one
FIELDS = ["distance", "size", "count"]
SIDES = ["bid", "ask"]


class BookStats:
    """Time-weighted sums. All the arrays start with [session, market, window]."""

    def __init__(self, session_count, market_count, window_count, depth):
        self.depth = depth
        shape = (session_count, market_count, window_count)
        self.spread_time = np.zeros(shape + (LARGEST_SPREAD + 1,), np.int64)
        self.invalid_time = np.zeros(shape, np.int64)
        self.valid_time = np.zeros(shape, np.int64)
        # The two sides are averaged. [..., field, level]
        self.level_sums = np.zeros(shape + (len(FIELDS), depth))

    def add_session(self, number, market, path, quotes, windows, block_rows):
        """Adds one market of one session."""
        for place, window in enumerate(windows):
            rows, lengths = quotes.durations(window.start_ns, window.end_ns)
            is_valid = quotes.is_valid[rows]
            spreads = np.minimum(quotes.spread[rows][is_valid], LARGEST_SPREAD)
            times = np.bincount(spreads, weights=lengths[is_valid], minlength=LARGEST_SPREAD + 1)
            self.spread_time[number, market, place] = times.astype(np.int64)
            self.valid_time[number, market, place] = np.sum(lengths[is_valid])
            self.invalid_time[number, market, place] = np.sum(lengths[~is_valid])
        self._add_levels(number, market, path, quotes, windows, block_rows)

    def _add_levels(self, number, market, path, quotes, windows, block_rows):
        """Sums distance, size and number of orders of each visible level."""
        columns = []
        for side in SIDES:
            for level in range(self.depth):
                for kind in ["price", "size", "count"]:
                    columns.append(side + "_" + kind + "_" + str(level))
        first_row = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=block_rows, columns=columns):
            last_row = first_row + batch.num_rows
            for place, window in enumerate(windows):
                rows, lengths = quotes.durations(window.start_ns, window.end_ns)
                start = max(rows.start, first_row)
                stop = min(rows.stop, last_row)
                if start < stop:
                    weights = lengths[start - rows.start:stop - rows.start] * quotes.is_valid[start:stop]
                    part = batch.slice(start - first_row, stop - start)
                    self.level_sums[number, market, place] += self._sum_levels(part, weights)
            first_row = last_row

    def _sum_levels(self, batch, weights):
        """Weighted sums of one block: [field, level], mean of the two sides."""
        sums = np.zeros((len(FIELDS), self.depth))
        weights = weights.astype(float)
        for side in SIDES:
            best_price = batch.column(side + "_price_0").to_numpy()
            for level in range(self.depth):
                suffix = "_" + str(level)
                price = batch.column(side + "_price" + suffix).to_numpy()
                size = batch.column(side + "_size" + suffix).to_numpy()
                count = batch.column(side + "_count" + suffix).to_numpy()
                for field, values in enumerate([np.abs(price - best_price), size, count]):
                    sums[field, level] += np.dot(weights, values) / len(SIDES)
        return sums

    def level_means(self, market, places):
        """Mean of each field and level over some windows of all the sessions: [field, level]."""
        sums = np.sum(self.level_sums[:, market][:, places], axis=(0, 1))
        return sums / np.sum(self.valid_time[:, market][:, places])
