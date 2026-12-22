"""Reads the messages of one market and puts the messages of each order together."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.eda.day_windows import label_times
from src.events.market_stream import to_codes
from src.events.merged_schema import ACTION_CODES, NO_VALUE

COLUMNS = ["ts_recv_ns", "symbol", "ts_event_ns", "action", "size", "order_id", "is_last_in_event",
           "distance_ticks", "new_distance_ticks"]
ORDER_ACTIONS = ["A", "C", "M", "F"]


class EventCounter:
    """Numbers the events of one market, block after block. The first event is 0."""

    def __init__(self):
        self.finished_count = 0

    def number(self, is_last):
        """Gives the event of each message. `is_last` must contain only one market."""
        finished = self.finished_count + np.cumsum(is_last)
        events = finished - is_last
        if len(finished) > 0:
            self.finished_count = int(finished[-1])
        return events.astype(np.int32)


def read_order_rows(path, symbol, symbol_codes, windows, block_rows):
    """Returns the messages A, C, M and F of one market, as one array per column.

    `window` uses ts_recv, like the other parts of the report. `ts_event_ns` is for the
    durations: inside one market, it is the clock of the exchange, without network delay.
    """
    counter = EventCounter()
    action_codes = [ACTION_CODES[action] for action in ORDER_ACTIONS]
    blocks = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=block_rows, columns=COLUMNS):
        table = pa.Table.from_batches([batch])
        is_market = to_codes(table["symbol"], symbol_codes) == symbol_codes[symbol]
        table = table.filter(pa.array(is_market))
        actions = to_codes(table["action"], ACTION_CODES)
        events = counter.number(table["is_last_in_event"].to_numpy())
        is_kept = np.isin(actions, action_codes)
        blocks.append({
            "order_id": table["order_id"].to_numpy()[is_kept],
            "ts_event_ns": table["ts_event_ns"].to_numpy()[is_kept],
            "event": events[is_kept],
            "action": actions[is_kept],
            "size": table["size"].to_numpy()[is_kept].astype(np.int32),
            "distance": table["distance_ticks"].fill_null(NO_VALUE).to_numpy()[is_kept],
            "new_distance": table["new_distance_ticks"].fill_null(NO_VALUE).to_numpy()[is_kept],
            "window": label_times(table["ts_recv_ns"].to_numpy(), windows)[is_kept],
        })
    rows = {}
    for name in list(blocks[0]):
        rows[name] = np.concatenate([block.pop(name) for block in blocks])
    return rows


def group_by_order(rows):
    """Sorts the rows by order. Inside one order, the order of the file is kept."""
    positions = np.argsort(rows["order_id"], kind="stable")
    for name in list(rows):
        rows[name] = rows[name][positions]
    return rows
