"""Reads one merged session and its book states, one column at a time to save memory."""

import numpy as np
import pyarrow.parquet as pq

from src.events.market_stream import to_codes
from src.events.merged_schema import ACTION_CODES, NO_STATE, NO_VALUE, SIDE_CODES, state_column

BOOK_LEVELS = 5            # levels used by the imbalance


class SessionData:
    """The messages of one session, in the order of the merged file."""

    def __init__(self, merged_path, state_paths, symbols, merged_names, open_ns):
        """state_paths, symbols, merged_names: one per market, in the same order."""
        self.merged_path = merged_path
        self.state_paths = state_paths
        self.merged_names = merged_names
        self.open_ns = open_ns
        symbol_codes = {symbol: code for code, symbol in enumerate(symbols)}
        self.market = self._read_codes("symbol", symbol_codes)
        self.action = self._read_codes("action", ACTION_CODES)
        self.row_count = len(self.market)

    def _read_codes(self, name, codes):
        """Reads a column of letters as whole numbers."""
        return to_codes(pq.read_table(self.merged_path, columns=[name])[name], codes)

    def read(self, name):
        """Reads one number column. A missing value becomes NO_VALUE."""
        column = pq.read_table(self.merged_path, columns=[name])[name]
        if column.null_count > 0:
            column = column.fill_null(NO_VALUE)
        return column.to_numpy()

    def read_sides(self):
        """Side of each message, as a code of SIDE_CODES."""
        return self._read_codes("side", SIDE_CODES)

    def is_action(self, letters):
        """True for the messages with one of these actions."""
        return np.isin(self.action, [ACTION_CODES[letter] for letter in letters])


class MarketBook:
    """The book states of one market, and the state to use for each of its messages.

    rows:   places of the messages of this market in the session
    before: state before the event of the message, -1 = no state yet
    after:  state known once the message has arrived, -1 = no state yet
    """

    def __init__(self, session, market_code):
        self.path = session.state_paths[market_code]
        self.rows = np.flatnonzero(session.market == market_code)
        pointer_name = state_column(session.merged_names[market_code])
        self.before = session.read(pointer_name)[self.rows]
        self.after = self._find_states_after(session)

    def _find_states_after(self, session):
        """The last message of an event closes it: the new book is known. Other messages keep the old book."""
        event_index = session.read("event_index")[self.rows]
        is_last = session.read("is_last_in_event")[self.rows]
        state_event_index = self.read_state("event_index")
        last_state = np.searchsorted(state_event_index, event_index, side="right") - 1
        return np.where(is_last, last_state, self.before).astype(np.int32)

    def read_state(self, name):
        """Reads one column of the book states."""
        return pq.read_table(self.path, columns=[name])[name].to_numpy()

    def read_quotes(self):
        """Best bid and best ask of each state, NO_VALUE when a side is empty."""
        quotes = []
        for side in ["bid", "ask"]:
            prices = self.read_state(side + "_price_0").astype(np.int32)
            is_empty = self.read_state(side + "_size_0") == 0
            prices[is_empty] = NO_VALUE
            quotes.append(prices)
        return quotes[0], quotes[1]


def take_states(values, state_rows):
    """Value of the state of each message. NO_VALUE when there is no state."""
    result = np.full(len(state_rows), NO_VALUE, dtype=np.int32)
    has_state = state_rows != NO_STATE
    result[has_state] = values[state_rows[has_state]]
    return result
