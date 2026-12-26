"""Quality counters of one session. They describe the data, they never change it."""

import collections

import numpy as np

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND
from src.normalization import mbo_schema

SECONDS_PER_HOUR = 3600
HOURS_PER_SESSION = 23
# All the fields that make a message what it is.
IDENTITY_FIELDS = ["sequence", "ts_event", "order_id", "price", "size", "action", "side", "flags"]


def is_filled_between(rows, first_row, second_row):
    """True if the order of these two messages is filled between them."""
    between = rows[first_row + 1:second_row]
    is_fill = (between["action"] == b"F") & (between["order_id"] == rows["order_id"][first_row])
    return bool(is_fill.any())


def count_duplicates(rows):
    """Counts the order messages (A, C, M) that are an exact copy of another one.

    Fills are excluded: one order can be filled twice for the same size in one packet.
    Snapshots are excluded too: they repeat old orders on purpose.
    An iceberg can be reloaded twice in one packet: M, then a new fill, then exactly the same M.
    The fill between the two shows that they are two real messages.
    """
    is_order = np.isin(rows["action"], [b"A", b"C", b"M"])
    is_real = (rows["flags"] & mbo_schema.FLAG_SNAPSHOT) == 0
    row_numbers = np.flatnonzero(is_order & is_real)
    selected = rows[row_numbers]
    if len(selected) < 2:
        return 0
    # A copy has the same packet and the same order, so sorting puts copies side by side.
    order = np.lexsort((selected["price"], selected["size"], selected["action"],
                        selected["order_id"], selected["sequence"]))
    is_copy = np.ones(len(selected) - 1, dtype=bool)
    for field in IDENTITY_FIELDS:
        values = selected[field][order]
        is_copy = is_copy & (values[1:] == values[:-1])
    copy_count = 0
    for place in np.flatnonzero(is_copy):
        # The sorting keeps the order of the file for two equal messages.
        if not is_filled_between(rows, row_numbers[order[place]], row_numbers[order[place + 1]]):
            copy_count = copy_count + 1
    return copy_count


def explain_fills(rows):
    """Splits the fill volume (F) by reason. Each F comes after its trade (T).

    - passive: the resting order that was hit. This is the normal case.
    - resting aggressor: an order already in the book was modified and crossed.
      It gets its own fill, on top of the passive one.
    - auction: no aggressor (side N), so both sides get a fill.
    """
    is_trade = rows["action"] == b"T"
    is_fill = rows["action"] == b"F"
    row_numbers = np.arange(len(rows))
    parent_rows = np.maximum.accumulate(np.where(is_trade, row_numbers, -1))[is_fill]
    if np.any(parent_rows < 0):
        raise ValueError("A fill has no trade before it")

    fills = rows[is_fill]
    parents = rows[parent_rows]
    is_auction = parents["side"] == b"N"
    is_resting_aggressor = ~is_auction & (fills["order_id"] == parents["order_id"])
    is_passive = ~is_auction & ~is_resting_aggressor
    volumes = {
        "fill_passive": int(fills["size"][is_passive].sum()),
        "fill_resting_aggressor": int(fills["size"][is_resting_aggressor].sum()),
        "fill_auction": int(fills["size"][is_auction].sum()),
    }
    return volumes


class SessionQuality:
    """Accumulates the counters of one session, block after block."""

    def __init__(self, session, tick_size, limits):
        self.session = session
        self.units_per_tick = int(round(tick_size * mbo_schema.PRICE_UNITS_PER_POINT))
        self.tick_size = tick_size
        self.limits = limits
        self.counts = collections.Counter()
        self.actions = collections.Counter()
        self.messages_per_hour = [0] * HOURS_PER_SESSION
        self.auctions = []
        self.lowest_trade_ticks = None
        self.highest_trade_ticks = None
        self.last_trade_ticks = None
        self.last_sequence = None
        self.last_ts_ns = None

    def update(self, rows):
        """Adds one block. A block must not cut a CME event (see align_blocks)."""
        is_snapshot = (rows["flags"] & mbo_schema.FLAG_SNAPSHOT) != 0
        self.counts["messages"] += len(rows)
        self.counts["snapshot_messages"] += int(is_snapshot.sum())
        for action in mbo_schema.ACTION_NAMES:
            self.actions[action] += int((rows["action"] == action.encode()).sum())
        self.counts["duplicates"] += count_duplicates(rows)
        self._update_sizes_and_prices(rows)
        self._update_clock(rows[~is_snapshot])
        self._update_trades(rows)

    def _update_sizes_and_prices(self, rows):
        """Counts sizes of 0 and prices of 0 or less, on messages that need them."""
        needs_values = ~np.isin(rows["action"], mbo_schema.ACTIONS_WITHOUT_PRICE)
        self.counts["zero_sizes"] += int((rows["size"][needs_values] == 0).sum())
        self.counts["bad_prices"] += int((rows["price"][needs_values] <= 0).sum())

    def _update_clock(self, rows):
        """Checks the order of the messages, then counts messages per hour and silences."""
        if len(rows) == 0:
            return
        sequences = rows["sequence"].astype(np.int64)
        times = rows["ts_recv"].astype(np.int64)
        if self.last_sequence is not None:
            sequences = np.concatenate([[self.last_sequence], sequences])
        self.counts["sequence_goes_back"] += int((np.diff(sequences) < 0).sum())
        self.last_sequence = int(sequences[-1])

        self.counts["before_open"] += int((times < self.session.open_ns).sum())
        self.counts["after_close"] += int((times >= self.session.close_ns).sum())
        is_open = (times >= self.session.open_ns) & (times < self.session.close_ns)
        open_times = times[is_open]
        if len(open_times) == 0:
            return
        hours = (open_times - self.session.open_ns) // (SECONDS_PER_HOUR * NANOSECONDS_PER_SECOND)
        for hour, count in enumerate(np.bincount(hours, minlength=HOURS_PER_SESSION)):
            self.messages_per_hour[hour] += int(count)

        if self.last_ts_ns is not None:
            open_times = np.concatenate([[self.last_ts_ns], open_times])
        self.last_ts_ns = int(open_times[-1])
        if len(open_times) > 1:
            silences = np.diff(open_times) / NANOSECONDS_PER_SECOND
            self.counts["long_silences"] += int((silences > self.limits["silence_seconds"]).sum())

    def _update_trades(self, rows):
        """Volumes, fills, auctions and price jumps."""
        trades = rows[rows["action"] == b"T"]
        if len(trades) == 0:
            return
        is_auction = trades["side"] == b"N"
        self.counts["trade_volume"] += int(trades["size"].sum())
        self.counts["trade_auction"] += int(trades["size"][is_auction].sum())
        for name, volume in explain_fills(rows).items():
            self.counts[name] += volume
        for trade in trades[is_auction]:
            price = int(trade["price"]) // self.units_per_tick * self.tick_size
            self.auctions.append((int(trade["ts_recv"]), price, int(trade["size"])))

        ticks = trades["price"] // self.units_per_tick
        self._update_price_range(int(ticks.min()), int(ticks.max()))
        if self.last_trade_ticks is not None:
            ticks = np.concatenate([[self.last_trade_ticks], ticks])
        self.last_trade_ticks = int(ticks[-1])
        jumps = np.abs(np.diff(ticks))
        self.counts["price_jumps"] += int((jumps > self.limits["trade_jump_ticks"]).sum())

    def _update_price_range(self, lowest, highest):
        """Keeps the lowest and the highest trade price of the session."""
        if self.lowest_trade_ticks is None:
            self.lowest_trade_ticks = lowest
            self.highest_trade_ticks = highest
        else:
            self.lowest_trade_ticks = min(self.lowest_trade_ticks, lowest)
            self.highest_trade_ticks = max(self.highest_trade_ticks, highest)

    def fill_volume(self):
        """Total volume of the F messages."""
        return (self.counts["fill_passive"] + self.counts["fill_resting_aggressor"]
                + self.counts["fill_auction"])

    def unexplained_fill_volume(self):
        """Fill volume that the known reasons do not explain. Must be 0.

        Outside auctions: passive fills = traded volume.
        In an auction: fills = 2 x traded volume.
        """
        normal_trades = self.counts["trade_volume"] - self.counts["trade_auction"]
        normal_gap = self.counts["fill_passive"] - normal_trades
        auction_gap = self.counts["fill_auction"] - 2 * self.counts["trade_auction"]
        return abs(normal_gap) + abs(auction_gap)

    def problems(self):
        """Lists the checks that failed. An empty list means that the session is clean."""
        failed = []
        for name in ["duplicates", "zero_sizes", "bad_prices", "sequence_goes_back"]:
            if self.counts[name] > 0:
                failed.append(name + ": " + str(self.counts[name]))
        if self.unexplained_fill_volume() > 0:
            failed.append("unexplained fill volume: " + str(self.unexplained_fill_volume()))
        return failed
