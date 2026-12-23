"""Aggressive orders and sweeps.

A T message carries the order_id of the aggressor. So one aggressive order = the T messages with
the same event and the same order_id. A sweep = one aggressive order filled at 2 prices or more.

Example: in one event, order 7 buys 1 at 100 and 6 at 101, then order 3 buys 1 at 101.
Order 7 is a sweep of 7 contracts on 2 levels. Order 3 is a follower of 1 contract: it is
probably a stop order started by the first one, and it is counted apart.
"""

import dataclasses

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.eda.day_windows import OUTSIDE, label_times
from src.eda.histograms import count_values
from src.eda.message_stats import LARGEST_SIZE
from src.eda.order_rows import EventCounter
from src.events.market_stream import to_codes
from src.events.merged_schema import ACTION_CODES, SIDE_CODES

COLUMNS = ["ts_recv_ns", "symbol", "action", "side", "price_ticks", "size", "order_id", "is_last_in_event"]
LEVEL_NAMES = ["1", "2", "3", "4", "5", "6 or more"]


@dataclasses.dataclass
class AggressiveOrders:
    """One value per aggressive order."""

    order_id: np.ndarray
    window: np.ndarray
    contracts: np.ndarray
    levels: np.ndarray            # number of different prices
    span_ticks: np.ndarray        # distance between the first and the last price
    is_first: np.ndarray          # False = another aggressive order comes before in the same event
    is_older: np.ndarray          # its order_id is smaller than the one of the first order of the event
    event: np.ndarray             # number of its event, see EventCounter
    side: np.ndarray              # code of the side of the aggressor


def read_trades(path, symbol, symbol_codes, windows, block_rows):
    """Returns the T messages of one market, as one array per column."""
    counter = EventCounter()
    blocks = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=block_rows, columns=COLUMNS):
        table = pa.Table.from_batches([batch])
        table = table.filter(pa.array(to_codes(table["symbol"], symbol_codes) == symbol_codes[symbol]))
        events = counter.number(table["is_last_in_event"].to_numpy())
        is_trade = to_codes(table["action"], ACTION_CODES) == ACTION_CODES["T"]
        trades = table.filter(pa.array(is_trade))
        blocks.append({
            "event": events[is_trade],
            "order_id": trades["order_id"].to_numpy(),
            "side": to_codes(trades["side"], SIDE_CODES),
            "price": trades["price_ticks"].to_numpy().astype(np.int64),
            "size": trades["size"].to_numpy().astype(np.int64),
            "window": label_times(trades["ts_recv_ns"].to_numpy(), windows),
        })
    trades = {}
    for name in blocks[0]:
        trades[name] = np.concatenate([block[name] for block in blocks])
    return trades


def group_trades(trades):
    """Groups the T messages by event and by aggressor. There must be no auction."""
    positions = np.lexsort((trades["price"], trades["order_id"], trades["event"]))
    event = trades["event"][positions]
    order_id = trades["order_id"][positions]
    price = trades["price"][positions]
    is_new_event = np.ones(len(positions), dtype=bool)
    is_new_event[1:] = event[1:] != event[:-1]
    is_new_order = is_new_event.copy()
    is_new_order[1:] |= order_id[1:] != order_id[:-1]
    is_new_price = is_new_order.copy()
    is_new_price[1:] |= price[1:] != price[:-1]
    starts = np.flatnonzero(is_new_order)
    ends = np.append(starts[1:], len(positions)) - 1
    # The first order of an event is the one with the first T message in the file.
    first_messages = np.minimum.reduceat(positions, starts)
    event_messages = np.minimum.reduceat(positions, np.flatnonzero(is_new_event))
    event_places = np.cumsum(is_new_event)[starts] - 1
    first_of_event = event_messages[event_places]
    return AggressiveOrders(
        order_id=order_id[starts],
        window=trades["window"][positions][starts],
        contracts=np.add.reduceat(trades["size"][positions], starts),
        levels=np.add.reduceat(is_new_price.astype(np.int64), starts),
        span_ticks=price[ends] - price[starts],
        is_first=first_messages == first_of_event,
        is_older=order_id[starts] < trades["order_id"][first_of_event],
        event=event[starts],
        side=trades["side"][positions][starts],
    )


class SweepStats:
    """Counts of all the sessions. The arrays start with [session, market]."""

    def __init__(self, session_count, market_count, window_count):
        shape = (session_count, market_count)
        level_count = len(LEVEL_NAMES)
        self.sizes = np.zeros(shape + (window_count, level_count, LARGEST_SIZE + 1), np.int64)
        self.contracts = np.zeros(shape + (window_count, level_count), np.int64)
        self.span_ticks = np.zeros(shape + (window_count, level_count), np.int64)
        self.most_levels = np.zeros(shape, np.int64)
        self.widest_span = np.zeros(shape, np.int64)
        self.followers = np.zeros(shape, np.int64)
        self.follower_contracts = np.zeros(shape, np.int64)
        self.older_followers = np.zeros(shape, np.int64)
        self.auction_contracts = np.zeros(shape, np.int64)
        self.repeated_orders = np.zeros(shape, np.int64)

    def add_session(self, number, market, path, symbol, symbol_codes, windows, block_rows):
        """Reads one market of one merged file."""
        trades = read_trades(path, symbol, symbol_codes, windows, block_rows)
        is_auction = trades["side"] == SIDE_CODES["N"]
        if np.any(trades["window"][~is_auction] == OUTSIDE):
            raise ValueError("A normal trade is outside the trading hours in " + str(path))
        self.auction_contracts[number, market] += np.sum(trades["size"][is_auction])
        for name in trades:
            trades[name] = trades[name][~is_auction]
        self.add_orders(number, market, group_trades(trades))

    def add_orders(self, number, market, orders):
        """Adds the first orders to the tables, and the followers to their own counts."""
        first = orders.is_first
        level_count = len(LEVEL_NAMES)
        level_places = np.minimum(orders.levels[first], level_count) - 1
        groups = orders.window[first].astype(np.int64) * level_count + level_places
        shape = self.contracts.shape[2:]
        group_count = shape[0] * shape[1]
        contracts = orders.contracts[first]
        self.sizes[number, market] += count_values(
            groups, contracts, group_count, LARGEST_SIZE + 1).reshape(shape + (-1,))
        self.contracts[number, market] += np.bincount(
            groups, weights=contracts, minlength=group_count).astype(np.int64).reshape(shape)
        self.span_ticks[number, market] += np.bincount(
            groups, weights=orders.span_ticks[first], minlength=group_count).astype(np.int64).reshape(shape)
        self.most_levels[number, market] = np.max(orders.levels)
        self.widest_span[number, market] = np.max(orders.span_ticks)
        self.followers[number, market] += np.count_nonzero(~first)
        self.follower_contracts[number, market] += np.sum(orders.contracts[~first])
        self.older_followers[number, market] += np.count_nonzero(~first & orders.is_older)
        self.repeated_orders[number, market] += len(orders.order_id) - len(np.unique(orders.order_id))
