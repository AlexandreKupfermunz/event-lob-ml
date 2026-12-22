"""Counts on the merged NQ + ES stream: actions, sizes, time between events, activity.

The merged file has no snapshot, so every row is a real market message.
All the arrays start with [session, market, window].
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.eda.day_windows import OUTSIDE, label_times
from src.eda.histograms import count_values, log_bin_count, to_log_bins
from src.events.market_stream import to_codes
from src.events.merged_schema import ACTION_CODES

COLUMNS = ["ts_recv_ns", "symbol", "action", "size", "is_last_in_event"]
SIZE_KINDS = ["A", "T"]                # new orders and trades
LARGEST_SIZE = 5000                    # larger sizes are counted as this one
NANOSECONDS_PER_MINUTE = 60_000_000_000
SESSION_MINUTES = 23 * 60


def read_blocks(path, symbol_codes, block_rows):
    """Yields the messages of one merged file as NumPy arrays, block by block."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=block_rows, columns=COLUMNS):
        table = pa.Table.from_batches([batch])
        yield {
            "ts_ns": table["ts_recv_ns"].to_numpy(),
            "market": to_codes(table["symbol"], symbol_codes),
            "action": to_codes(table["action"], ACTION_CODES),
            "size": table["size"].to_numpy().astype(np.int64),
            "is_last": table["is_last_in_event"].to_numpy(),
        }


class MessageStats:
    """Adds the blocks of every session, and keeps only the counts."""

    def __init__(self, symbols, session_count, window_count, context_messages):
        self.symbol_codes = {symbol: number for number, symbol in enumerate(symbols)}
        self.market_count = len(symbols)
        self.window_count = window_count
        self.context_messages = context_messages
        shape = (session_count, self.market_count, window_count)
        # The last window of `actions` is for the messages outside the trading hours.
        self.actions = np.zeros((session_count, self.market_count, window_count + 1, len(ACTION_CODES)), np.int64)
        self.sizes = np.zeros(shape + (len(SIZE_KINDS), LARGEST_SIZE + 1), np.int64)
        self.event_gaps = np.zeros(shape + (log_bin_count(),), np.int64)
        self.context_spans = np.zeros((session_count, window_count, log_bin_count()), np.int64)
        self.minute_messages = np.zeros((session_count, self.market_count, SESSION_MINUTES), np.int64)
        self.minute_volumes = np.zeros((session_count, self.market_count, SESSION_MINUTES), np.int64)

    def add_session(self, number, path, windows, block_rows):
        """Reads one merged file."""
        last_event_times = [None] * self.market_count
        context_times = []
        row_count = 0
        for block in read_blocks(path, self.symbol_codes, block_rows):
            labels = label_times(block["ts_ns"], windows)
            self._add_actions(number, block, labels)
            self._add_minutes(number, block, windows[0].start_ns)
            for market in range(self.market_count):
                is_market = block["market"] == market
                self._add_sizes(number, market, block, labels, is_market)
                last_event_times[market] = self._add_gaps(
                    number, market, block, windows, is_market, last_event_times[market],
                )
            first = (-row_count) % self.context_messages
            context_times.append(block["ts_ns"][first::self.context_messages])
            row_count = row_count + len(labels)
        self._add_context_spans(number, np.concatenate(context_times), windows)
        return row_count

    def _add_actions(self, number, block, labels):
        """Counts each action. The label OUTSIDE (-1) is moved to the last place."""
        places = np.where(labels == OUTSIDE, self.window_count, labels)
        groups = block["market"].astype(np.int64) * (self.window_count + 1) + places
        group_count = self.market_count * (self.window_count + 1)
        counts = count_values(groups, block["action"], group_count, len(ACTION_CODES))
        self.actions[number] += counts.reshape(self.actions.shape[1:])

    def _add_minutes(self, number, block, open_ns):
        """Counts messages and traded contracts per minute of the session."""
        minutes = (block["ts_ns"] - open_ns) // NANOSECONDS_PER_MINUTE
        is_inside = (minutes >= 0) & (minutes < SESSION_MINUTES)
        is_trade = is_inside & (block["action"] == ACTION_CODES["T"])
        for market in range(self.market_count):
            is_market = block["market"] == market
            chosen = minutes[is_inside & is_market]
            self.minute_messages[number, market] += np.bincount(chosen, minlength=SESSION_MINUTES)
            trades = is_trade & is_market
            volumes = np.bincount(minutes[trades], weights=block["size"][trades], minlength=SESSION_MINUTES)
            self.minute_volumes[number, market] += volumes.astype(np.int64)

    def _add_sizes(self, number, market, block, labels, is_market):
        """Counts the size of the new orders and of the trades."""
        for place, action in enumerate(SIZE_KINDS):
            chosen = is_market & (labels != OUTSIDE) & (block["action"] == ACTION_CODES[action])
            counts = count_values(labels[chosen], block["size"][chosen], self.window_count, LARGEST_SIZE + 1)
            self.sizes[number, market, :, place] += counts

    def _add_gaps(self, number, market, block, windows, is_market, last_time):
        """Measures the time between two events of the same market.

        Returns the time of the last event, for the next block.
        """
        times = block["ts_ns"][is_market & block["is_last"]]
        if last_time is not None:
            times = np.concatenate([[last_time], times])
        if len(times) == 0:
            return None
        starts = label_times(times[:-1], windows)
        ends = label_times(times[1:], windows)
        is_inside = (starts != OUTSIDE) & (ends != OUTSIDE)
        bins = to_log_bins(np.diff(times)[is_inside])
        self.event_gaps[number, market] += count_values(
            starts[is_inside], bins, self.window_count, log_bin_count(),
        )
        return times[-1]

    def _add_context_spans(self, number, times, windows):
        """Measures how long `context_messages` messages last in the merged stream."""
        starts = label_times(times[:-1], windows)
        ends = label_times(times[1:], windows)
        is_inside = (starts == ends) & (starts != OUTSIDE)
        bins = to_log_bins(np.diff(times)[is_inside])
        self.context_spans[number] += count_values(starts[is_inside], bins, self.window_count, log_bin_count())
