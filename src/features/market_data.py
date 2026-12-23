"""Everything the features need from one market and one session.

Each piece of data has the time when it is known:
- a message: its own `ts_recv_ns`,
- a book state: the end of its event,
- an aggressive order: the end of its event too. In the middle of an event, we cannot know
  if the order has finished to eat the levels.
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.eda.order_rows import EventCounter
from src.eda.quotes import load_quotes
from src.eda.sweep_stats import group_trades
from src.events.market_stream import to_codes
from src.events.merged_schema import ACTION_CODES, SIDE_CODES
from src.labels.price_path import PricePath

MESSAGE_COLUMNS = ["ts_recv_ns", "symbol", "action", "side", "price_ticks", "size", "order_id", "is_last_in_event"]


class TradeTable:
    """One row per aggressive order, in time order. Auctions are not in it."""

    def __init__(self, ts_ns, is_buy, contracts, levels):
        self.ts_ns = ts_ns
        self.direction = np.where(is_buy, 1, -1)
        self.contracts = contracts
        self.is_sweep = levels >= 2


class StateFile:
    """Reads the columns of a `book_state` file one by one: all of them would not fit in memory."""

    def __init__(self, path):
        self.path = path

    def read(self, name):
        """One column, as whole numbers."""
        return pq.read_table(self.path, columns=[name])[name].to_numpy()


class MarketData:
    """One market, one session. `states` has a method `read(name)`."""

    def __init__(self, message_ts_ns, trades, quotes, states):
        self.message_ts_ns = message_ts_ns
        self.trades = trades
        self.quotes = quotes
        self.path = PricePath(quotes)
        self.states = states


def read_messages(path, symbol, symbol_codes, block_rows):
    """Reads one market of a merged file. Returns (time of each message, TradeTable)."""
    counter = EventCounter()
    message_blocks = []
    event_end_blocks = []
    trade_blocks = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=block_rows, columns=MESSAGE_COLUMNS):
        table = pa.Table.from_batches([batch])
        table = table.filter(pa.array(to_codes(table["symbol"], symbol_codes) == symbol_codes[symbol]))
        times = table["ts_recv_ns"].to_numpy()
        is_last = table["is_last_in_event"].to_numpy()
        message_blocks.append(times)
        event_end_blocks.append(times[is_last])
        trade_blocks.append(select_trades(table, counter.number(is_last)))
    trades = {}
    for name in trade_blocks[0]:
        trades[name] = np.concatenate([block[name] for block in trade_blocks])
    return np.concatenate(message_blocks), build_trade_table(trades, np.concatenate(event_end_blocks))


def select_trades(table, events):
    """The T messages with a side. An auction has no aggressor, so it is not kept."""
    sides = to_codes(table["side"], SIDE_CODES)
    is_trade = to_codes(table["action"], ACTION_CODES) == ACTION_CODES["T"]
    is_kept = is_trade & (sides != SIDE_CODES["N"])
    trades = table.filter(pa.array(is_kept))
    return {
        "event": events[is_kept],
        "order_id": trades["order_id"].to_numpy(),
        "side": sides[is_kept],
        "price": trades["price_ticks"].to_numpy().astype(np.int64),
        "size": trades["size"].to_numpy().astype(np.int64),
        "window": np.zeros(np.count_nonzero(is_kept), dtype=np.int8),       # not used here
    }


def build_trade_table(trades, event_end_ns):
    """Groups the trades by aggressive order. An event without an end is not known yet."""
    orders = group_trades(trades)
    is_finished = orders.event < len(event_end_ns)
    return TradeTable(
        ts_ns=event_end_ns[orders.event[is_finished]],
        is_buy=orders.side[is_finished] == SIDE_CODES["B"],
        contracts=orders.contracts[is_finished],
        levels=orders.levels[is_finished],
    )


def load_market(merged_path, state_path, symbol, symbol_codes, block_rows):
    """Loads one market of one session."""
    message_ts_ns, trades = read_messages(merged_path, symbol, symbol_codes, block_rows)
    return MarketData(message_ts_ns, trades, load_quotes(state_path), StateFile(state_path))
