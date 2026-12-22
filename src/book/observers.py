"""Observers of the replay: they read the book at each event and write Parquet files.

BookStateObserver: the visible levels after each event, with OFI and volumes.
QueueObserver: the place of each order in its queue, before the event.
"""

import array
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.book.flow import order_flow_imbalance

ROWS_PER_GROUP = 500_000
UNKNOWN = -1


class ColumnWriter:
    """Writes rows of whole numbers to a Parquet file, group by group.

    The file has a temporary name until it is complete, like in phase 2.
    """

    def __init__(self, path, column_types, delta_columns, metadata):
        self.final_path = pathlib.Path(path)
        self.temporary_path = pathlib.Path(str(path) + ".partial")
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self.schema = pa.schema(column_types).with_metadata(metadata)
        self.values = array.array("q")
        self.row_count = 0
        other_columns = []
        for name in self.schema.names:
            if name not in delta_columns:
                other_columns.append(name)
        self.writer = pq.ParquetWriter(
            self.temporary_path, self.schema, compression="zstd", use_dictionary=other_columns,
            column_encoding={name: "DELTA_BINARY_PACKED" for name in delta_columns},
        )

    def add_row(self, row):
        """Adds one row. The values are in the order of the columns."""
        self.values.extend(row)
        self.row_count += 1
        if len(self.values) >= ROWS_PER_GROUP * len(self.schema):
            self._write_group()

    def _write_group(self):
        """Writes the waiting rows."""
        table = np.frombuffer(self.values, dtype=np.int64).reshape(-1, len(self.schema))
        columns = []
        for number, field in enumerate(self.schema):
            columns.append(pa.array(table[:, number]).cast(field.type))
        self.writer.write_table(pa.Table.from_arrays(columns, schema=self.schema))
        self.values = array.array("q")

    def finish(self):
        """Writes the last rows and gives the file its final name."""
        if len(self.values) > 0:
            self._write_group()
        self.writer.close()
        self.temporary_path.replace(self.final_path)


def build_state_columns(depth):
    """Lists the columns of the book state file."""
    columns = [("event_index", pa.int64()), ("ts_recv_ns", pa.int64()), ("ofi", pa.int32())]
    for side in ["bid", "ask"]:
        for name in ["added", "cancelled", "executed"]:
            columns.append((side + "_" + name, pa.int32()))
    for side in ["bid", "ask"]:
        for level in range(depth):
            columns.append((side + "_price_" + str(level), pa.int32()))
            columns.append((side + "_size_" + str(level), pa.int32()))
            columns.append((side + "_count_" + str(level), pa.int32()))
    return columns


def flatten_levels(book_side, depth):
    """Returns [price, size, count, price, size, count, ...]. A missing level is 0, 0, 0."""
    values = []
    for level in book_side.top_levels(depth):
        values.extend(level)
    missing = depth * 3 - len(values)
    if missing > 0:
        values.extend([0] * missing)
    return values


class BookStateObserver:
    """One row per event that changes the visible levels. The other events are skipped.

    To know the book at any event, take the last row at or before its event_index.
    `event_index` is the last message of the event, so the row is known at `ts_recv_ns`.
    """

    def __init__(self, path, depth, metadata):
        self.depth = depth
        self.writer = ColumnWriter(path, build_state_columns(depth), ["event_index", "ts_recv_ns"], metadata)
        self.bid_before = None
        self.ask_before = None
        self.bid_levels = None
        self.ask_levels = None

    def before_event(self, book, event):
        """Keeps the best prices and sizes, for the OFI."""
        self.bid_before = book.bids.best_level()
        self.ask_before = book.asks.best_level()

    def after_event(self, book, event, flow):
        """Writes a row if a visible level changed."""
        bids = flow.bids
        asks = flow.asks
        is_bid_changed = bids.near_added + bids.near_cancelled + bids.near_executed > 0
        is_ask_changed = asks.near_added + asks.near_cancelled + asks.near_executed > 0
        if is_bid_changed or self.bid_levels is None:
            self.bid_levels = flatten_levels(book.bids, self.depth)
        if is_ask_changed or self.ask_levels is None:
            self.ask_levels = flatten_levels(book.asks, self.depth)
        if is_bid_changed or is_ask_changed:
            imbalance = order_flow_imbalance(
                self.bid_before, self.ask_before, book.bids.best_level(), book.asks.best_level(),
            )
            last_message = event[-1]
            row = [last_message.event_index, last_message.ts_ns, imbalance,
                   bids.near_added, bids.near_cancelled, bids.near_executed,
                   asks.near_added, asks.near_cancelled, asks.near_executed]
            self.writer.add_row(row + self.bid_levels + self.ask_levels)

    def finish(self):
        """Closes the file."""
        self.writer.finish()


QUEUE_COLUMNS = [
    ("event_index", pa.int64()),         # the message
    ("distance_ticks", pa.int32()),      # from the best price of its side, 0 = best, < 0 = better
    ("orders_ahead", pa.int32()),        # -1 when the order is not in the book yet
    ("contracts_ahead", pa.int32()),     # -1 when the order is not in the book yet
]


class QueueObserver:
    """One row per message A, C, M or F: the place of the order BEFORE the event.

    The book is not consistent inside an event, so the place is never read there.
    For an A, it is the queue that the new order finds at its price.
    """

    def __init__(self, path, metadata):
        self.writer = ColumnWriter(path, QUEUE_COLUMNS, ["event_index"], metadata)

    def before_event(self, book, event):
        """Writes the rows of the event."""
        for message in event:
            if message.action == "A":
                self._write_new_order(book, message)
            elif message.action == "C" or message.action == "M" or message.action == "F":
                self._write_known_order(book, message)

    def after_event(self, book, event, flow):
        """Nothing to do: everything is read before the event."""

    def _write_new_order(self, book, message):
        """An A: all the orders at its price are ahead."""
        book_side = book.get_side(message.side)
        level = book_side.levels.get(message.price)
        if level is None:
            orders_ahead = 0
            contracts_ahead = 0
        else:
            orders_ahead = len(level.queue)
            contracts_ahead = level.total_size
        distance = self._distance(book_side, message.price)
        self.writer.add_row((message.event_index, distance, orders_ahead, contracts_ahead))

    def _write_known_order(self, book, message):
        """A C, M or F: the order is in the book, except if it arrived in this same event."""
        order = book.orders.get(message.order_id)
        if order is None and message.side == "N":
            # Fill of an auction, for an order that never waited in the book.
            self.writer.add_row((message.event_index, 0, UNKNOWN, UNKNOWN))
        elif order is None:
            distance = self._distance(book.get_side(message.side), message.price)
            self.writer.add_row((message.event_index, distance, UNKNOWN, UNKNOWN))
        else:
            distance = self._distance(book.get_side(order.side), order.price)
            orders_ahead, contracts_ahead = book.queue_position(message.order_id)
            self.writer.add_row((message.event_index, distance, orders_ahead, contracts_ahead))

    def _distance(self, book_side, price):
        """Distance to the best price of the same side, in ticks."""
        best_price = book_side.best_price()
        if best_price is None:
            return 0
        return (best_price - price) * book_side.sign

    def finish(self):
        """Closes the file."""
        self.writer.finish()
