"""A sanity check of the OFI: does it move with the mid price in the SAME window?

This is not a prediction. Cont, Kukanov and Stoikov (2014) find a strong link between the OFI
and the price change of the same window. If we do not find it, our OFI is probably wrong.
The link with the NEXT window is measured too: only this one could be useful to predict.
"""

import numpy as np

from src.book.flow import order_flow_imbalance

MINUTES_AFTER_SESSION_OPEN = 930       # 18:00 ET + 15 h 30 = 9:30 ET
CASH_SESSION_MINUTES = 390             # 9:30 to 16:00 ET
NANOSECONDS_PER_SECOND = 1_000_000_000


class OfiCheckObserver:
    """Sums the OFI and reads the mid price, per window, during the US cash session."""

    def __init__(self, session_open_ns, window_seconds):
        self.window_ns = window_seconds * NANOSECONDS_PER_SECOND
        self.start_ns = session_open_ns + MINUTES_AFTER_SESSION_OPEN * 60 * NANOSECONDS_PER_SECOND
        window_count = CASH_SESSION_MINUTES * 60 // window_seconds
        self.imbalances = np.zeros(window_count)
        self.last_mids = np.full(window_count, np.nan)
        self.bid_before = None
        self.ask_before = None

    def before_event(self, book, event):
        """Keeps the best prices and sizes."""
        self.bid_before = book.bids.best_level()
        self.ask_before = book.asks.best_level()

    def after_event(self, book, event, flow):
        """Adds the OFI of the event to its window."""
        window = (event[-1].ts_ns - self.start_ns) // self.window_ns
        if window < 0 or window >= len(self.imbalances):
            return
        bid = book.bids.best_level()
        ask = book.asks.best_level()
        if bid is None or ask is None:
            return
        self.imbalances[window] += order_flow_imbalance(self.bid_before, self.ask_before, bid, ask)
        self.last_mids[window] = (bid[0] + ask[0]) / 2

    def finish(self):
        """Nothing to close."""

    def results(self):
        """Returns (R2 with the same window, R2 with the next window, number of windows)."""
        moves = np.diff(self.last_mids)
        same = correlation_squared(self.imbalances[1:], moves)
        following = correlation_squared(self.imbalances[:-1], moves)
        return same, following, len(moves)


def correlation_squared(first, second):
    """R2 of a simple linear regression. Windows without a price are skipped."""
    is_known = np.isfinite(first) & np.isfinite(second)
    first = first[is_known]
    second = second[is_known]
    if len(first) < 3 or np.std(first) == 0 or np.std(second) == 0:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1] ** 2)
