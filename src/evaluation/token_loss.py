"""Loss of the next message, in bits: per field, per market, per part of the day.

Loss of one field = -log2(probability given to what really happened).
Example: the model gave 25% to "C" and a C came: 2 bits. It gave 50%: 1 bit.
The loss of a message = the sum of its fields.

The first message of each event is also counted apart. Inside an event, the next message is easy
(after a T comes an F), so the mean over all the messages looks better than it is.
"""

import numpy as np

from src.tokenizer.fields import FIELD_COLUMNS

EVERY_MESSAGE = "every message"
FIRST_OF_EVENT = "first message of each event"


def find_event_starts(tokens, vocabulary):
    """True for the first message of each event. Each market has its own events, even in the merged stream."""
    markets = np.asarray(tokens[:, FIELD_COLUMNS["market"]])
    is_last = np.asarray(tokens[:, FIELD_COLUMNS["is_last_in_event"]]) == vocabulary.category_id(
        "is_last_in_event", "yes")
    is_start = np.zeros(len(tokens), dtype=bool)
    for market_name in vocabulary.market_names:
        rows = np.flatnonzero(markets == vocabulary.category_id("market", market_name))
        if len(rows) > 0:
            is_start[rows[0]] = True
            is_start[rows[1:]] = is_last[rows[:-1]]
    return is_start


class LossTable:
    """Adds the losses of many messages, then gives the means."""

    def __init__(self, field_names, market_names, window_names):
        self.field_names = field_names
        self.market_names = market_names
        self.window_names = window_names
        # One more window for the messages outside the session (before the open, after the close).
        shape = (len(market_names), len(window_names) + 1, 2)
        self.counts = np.zeros(shape, dtype=np.int64)
        self.sums = np.zeros(shape + (len(field_names),), dtype=np.float64)

    def add(self, bits, markets, windows, is_event_start):
        """bits: [message, field]. markets: place of the market. windows: number of the window, -1 = outside."""
        windows = np.where(windows < 0, len(self.window_names), windows)
        cells = (markets * self.counts.shape[1] + windows) * 2 + is_event_start
        self.counts += np.bincount(cells, minlength=self.counts.size).reshape(self.counts.shape)
        for place in range(len(self.field_names)):
            sums = np.bincount(cells, weights=bits[:, place], minlength=self.counts.size)
            self.sums[..., place] += sums.reshape(self.counts.shape)

    def _select(self, array, market_name, window_name, messages):
        """Adds the cells asked for. None = all the markets, or all the windows."""
        if market_name is not None:
            place = self.market_names.index(market_name)
            array = array[place:place + 1]
        if window_name is not None:
            place = self.window_names.index(window_name)
            array = array[:, place:place + 1]
        if messages == FIRST_OF_EVENT:
            array = array[:, :, 1:]
        return array.sum(axis=(0, 1, 2))

    def message_count(self, market_name=None, window_name=None, messages=EVERY_MESSAGE):
        """Number of messages."""
        return int(self._select(self.counts, market_name, window_name, messages))

    def field_means(self, market_name=None, window_name=None, messages=EVERY_MESSAGE):
        """Mean bits of each field."""
        count = self.message_count(market_name, window_name, messages)
        if count == 0:
            return np.full(len(self.field_names), np.nan)
        return self._select(self.sums, market_name, window_name, messages) / count

    def total(self, field_names=None, **selection):
        """Mean bits per message: sum of the chosen fields, or of all the fields."""
        means = self.field_means(**selection)
        if field_names is None:
            return float(means.sum())
        return float(sum(means[self.field_names.index(name)] for name in field_names))
