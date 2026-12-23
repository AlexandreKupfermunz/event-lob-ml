"""Raw values of the fields that describe the message itself.

Every function returns one whole number per message of the session, NO_VALUE = no value.
A duration is never negative, so NO_VALUE is not ambiguous.
Only the message and the messages before it are used.
"""

import numpy as np

from src.events.merged_schema import ACTION_CODES, NO_VALUE, SIDE_CODES

SMALLER = 0
SAME = 1
LARGER = 2
NANOSECONDS_PER_MINUTE = 60_000_000_000


def compute_gaps(ts_ns):
    """Time since the message before, in the whole array."""
    gaps = np.full(len(ts_ns), NO_VALUE, dtype=np.int64)
    gaps[1:] = np.diff(ts_ns)
    return gaps


def compute_market_gaps(ts_ns, market, market_count):
    """Time since the last message of the same market."""
    gaps = np.full(len(ts_ns), NO_VALUE, dtype=np.int64)
    for code in range(market_count):
        rows = np.flatnonzero(market == code)
        gaps[rows] = compute_gaps(ts_ns[rows])
    return gaps


def compute_minutes(ts_ns, open_ns):
    """Whole minutes since 18:00 New York. Negative before the open."""
    return ((ts_ns - open_ns) // NANOSECONDS_PER_MINUTE).astype(np.int32)


def compute_trade_distance(side, price, best_bid, best_ask):
    """Distance of the price of a T, on the side of the orders that are hit.

    An aggressive buy at the best ask gives 0. One tick above the best ask gives 1.
    """
    distance = np.full(len(side), NO_VALUE, dtype=np.int32)
    is_buy = (side == SIDE_CODES["B"]) & (best_ask != NO_VALUE)
    is_sell = (side == SIDE_CODES["A"]) & (best_bid != NO_VALUE)
    distance[is_buy] = price[is_buy] - best_ask[is_buy]
    distance[is_sell] = best_bid[is_sell] - price[is_sell]
    return distance


class OrderHistory:
    """The messages of one market sorted by order, then by time.

    `has_past` is True for a message that is not the first one of its order.
    """

    def __init__(self, rows, order_id):
        """rows: messages of one market that belong to an order (all but N)."""
        sorting = np.argsort(order_id, kind="stable")
        self.sorted_rows = rows[sorting].astype(np.int32)
        sorted_ids = order_id[sorting]
        self.has_past = np.zeros(len(rows), dtype=bool)
        self.has_past[1:] = sorted_ids[1:] == sorted_ids[:-1]

    def _find_first_places(self):
        """Sorted place of the first message of each order."""
        places = np.arange(len(self.sorted_rows), dtype=np.int32)
        return np.maximum.accumulate(np.where(self.has_past, np.int32(0), places))

    def fill_ages(self, ages, ts_ns):
        """Time since the last message of the same order. Writes in `ages`."""
        times = ts_ns[self.sorted_rows]
        differences = np.diff(times, prepend=times[:1])
        ages[self.sorted_rows[self.has_past]] = differences[self.has_past]

    def fill_size_changes(self, changes, action, size):
        """New size of each M against the size left after the fills. Writes in `changes`."""
        sorted_action = action[self.sorted_rows]
        sorted_size = size[self.sorted_rows].astype(np.int64)
        places = np.arange(len(sorted_action), dtype=np.int32)
        sets_size = np.isin(sorted_action, [ACTION_CODES["A"], ACTION_CODES["M"]])
        last_set = np.maximum.accumulate(np.where(sets_size, places, np.int32(-1)))
        is_fill = sorted_action == ACTION_CODES["F"]
        filled = np.cumsum(np.where(is_fill, sorted_size, 0))

        modified = np.flatnonzero((sorted_action == ACTION_CODES["M"]) & self.has_past)
        known_place = last_set[modified - 1]
        is_known = known_place >= self._find_first_places()[modified]
        modified = modified[is_known]
        known_place = known_place[is_known]
        size_left = sorted_size[known_place] - (filled[modified - 1] - filled[known_place])
        difference = sorted_size[modified] - size_left
        target_rows = self.sorted_rows[modified]
        changes[target_rows[difference < 0]] = SMALLER
        changes[target_rows[difference == 0]] = SAME
        changes[target_rows[difference > 0]] = LARGER


def read_order_history(session, market_code):
    """Messages of one market, sorted by order. An N belongs to no order."""
    has_order = session.action != ACTION_CODES["N"]
    rows = np.flatnonzero((session.market == market_code) & has_order)
    return OrderHistory(rows, session.read("order_id")[rows])


def compute_order_ages(session, ts_ns, market_count):
    """Time since the last message of the same order, for all the markets."""
    ages = np.full(session.row_count, NO_VALUE, dtype=np.int64)
    for market_code in range(market_count):
        read_order_history(session, market_code).fill_ages(ages, ts_ns)
    return ages


def compute_size_changes(session, market_count):
    """Change of size of each M, for all the markets."""
    changes = np.full(session.row_count, NO_VALUE, dtype=np.int32)
    size = session.read("size")
    for market_code in range(market_count):
        read_order_history(session, market_code).fill_size_changes(changes, session.action, size)
    return changes
