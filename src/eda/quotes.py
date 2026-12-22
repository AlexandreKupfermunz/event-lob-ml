"""Best bid and ask of one session, and the state of the market at any time.

A quote is valid if both sides exist and the book is not crossed. The crossed book of the
pre-open and of the pauses is never used. A quote is known only at its `ts_recv_ns`.
"""

import numpy as np
import pyarrow.parquet as pq

COLUMNS = ["ts_recv_ns", "bid_price_0", "bid_size_0", "ask_price_0", "ask_size_0"]
BASIS_POINTS = 10_000


class Quotes:
    """One row per book state. Prices are in ticks."""

    def __init__(self, ts_ns, bid, ask, is_valid):
        self.ts_ns = ts_ns
        self.is_valid = is_valid
        self.spread = ask - bid
        self.mid = (bid + ask) / 2

    def rows_at(self, times_ns):
        """Row of the last quote at or before each time. -1 = no quote yet."""
        return np.searchsorted(self.ts_ns, times_ns, side="right") - 1

    def sample(self, times_ns):
        """Mid price and spread at each time, in ticks. NaN when there is no valid quote."""
        rows = self.rows_at(times_ns)
        is_known = (rows >= 0) & self.is_valid[rows]
        mids = np.where(is_known, self.mid[rows], np.nan)
        spreads = np.where(is_known, self.spread[rows], np.nan)
        return mids, spreads

    def durations(self, start_ns, end_ns):
        """Rows alive in [start, end), and how long each one lasts inside it, in ns."""
        first = max(int(self.rows_at(start_ns)), 0)
        last = int(np.searchsorted(self.ts_ns, end_ns, side="left"))
        times = np.clip(self.ts_ns[first:last], start_ns, end_ns)
        lengths = np.diff(times, append=end_ns)
        return slice(first, last), lengths


def load_quotes(path):
    """Reads the best prices of one `book_state` file."""
    table = pq.read_table(path, columns=COLUMNS)
    bid = table["bid_price_0"].to_numpy()
    ask = table["ask_price_0"].to_numpy()
    has_both_sides = (table["bid_size_0"].to_numpy() > 0) & (table["ask_size_0"].to_numpy() > 0)
    return Quotes(table["ts_recv_ns"].to_numpy(), bid, ask, has_both_sides & (ask > bid))


def to_basis_points(mids):
    """Moves between consecutive mid prices, in basis points."""
    return np.diff(mids) / mids[:-1] * BASIS_POINTS
