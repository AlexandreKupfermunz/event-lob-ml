"""One market of the merge: its real messages and the index of its book states."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.events.merged_schema import ACTION_CODES, NO_VALUE, SIDE_CODES

MESSAGE_COLUMNS = ["event_index", "ts_recv_ns", "ts_event_ns", "action", "side", "price_ticks",
                   "size", "order_id", "is_last_in_event"]
PLACE_COLUMNS = ["distance_ticks", "orders_ahead", "contracts_ahead"]
ACTIONS_WITH_PLACE = ["A", "C", "M", "F"]


def find_real_rows(is_last, is_snapshot):
    """Returns True for each message that belongs to a real market event.

    An event is a snapshot if its LAST message is flagged. The first message of the
    Sunday snapshot (the R) has no flag, so a filter on `is_snapshot` alone would keep it.
    """
    last_rows = np.flatnonzero(is_last)
    if len(last_rows) == 0 or last_rows[-1] != len(is_last) - 1:
        raise ValueError("The file stops in the middle of an event")
    event_lengths = np.diff(last_rows, prepend=-1)
    is_real_event = ~is_snapshot[last_rows]
    return np.repeat(is_real_event, event_lengths)


def to_codes(column, codes_by_letter):
    """Turns a column of letters into whole numbers. The codes do not depend on the file."""
    parts = []
    for chunk in column.chunks:
        lookup = np.array([codes_by_letter[letter] for letter in chunk.dictionary.to_pylist()], dtype=np.int8)
        parts.append(lookup[chunk.indices.to_numpy()])
    if len(parts) == 0:
        return np.empty(0, dtype=np.int8)
    return np.concatenate(parts)


class RowReader:
    """Reads a Parquet file from the start to the end, with the number of rows we ask for."""

    def __init__(self, path, columns, batch_rows, is_kept=None):
        """is_kept: one True or False per row of the file. None keeps every row."""
        parquet_file = pq.ParquetFile(path)
        self.batches = parquet_file.iter_batches(batch_size=batch_rows, columns=columns)
        self.waiting = parquet_file.schema_arrow.empty_table().select(columns)
        self.is_kept = is_kept
        self.file_row = 0

    def read(self, row_count):
        """Returns the next rows as an Arrow table."""
        parts = [self.waiting]
        waiting_count = self.waiting.num_rows
        while waiting_count < row_count:
            part = self._next_part()
            parts.append(part)
            waiting_count = waiting_count + part.num_rows
        rows = pa.concat_tables(parts)
        self.waiting = rows.slice(row_count)
        return rows.slice(0, row_count)

    def _next_part(self):
        """Reads one batch and removes the rows that are not kept."""
        batch = next(self.batches, None)
        if batch is None:
            raise ValueError("The file has fewer rows than expected")
        table = pa.Table.from_batches([batch])
        first_row = self.file_row
        self.file_row = first_row + table.num_rows
        if self.is_kept is not None:
            table = table.filter(pa.array(self.is_kept[first_row:self.file_row]))
        return table


class BookStateIndex:
    """What the merge needs from one `book_state` file: when each row is known, and the best prices."""

    def __init__(self, path):
        columns = ["event_index", "ts_recv_ns", "bid_price_0", "bid_size_0", "ask_price_0", "ask_size_0"]
        table = pq.read_table(path, columns=columns)
        self.event_index = table["event_index"].to_numpy()
        self.ts_recv_ns = table["ts_recv_ns"].to_numpy()
        self.best_bid = self._read_best_price(table, "bid")
        self.best_ask = self._read_best_price(table, "ask")

    def _read_best_price(self, table, side):
        """Best price of one side. A size of 0 means that this side is empty."""
        prices = table[side + "_price_0"].to_numpy()
        sizes = table[side + "_size_0"].to_numpy()
        return np.where(sizes == 0, NO_VALUE, prices).astype(np.int32)


class MarketStream:
    """The real messages of one market for one session. Snapshots are removed."""

    def __init__(self, name, symbol, mbo_path, state_path, queue_path, batch_rows):
        self.name = name
        self.symbol = symbol
        self.mbo_path = mbo_path
        self.state_path = state_path
        self.batch_rows = batch_rows
        flags = pq.read_table(mbo_path, columns=["ts_recv_ns", "is_last_in_event", "is_snapshot"])
        self.is_real = find_real_rows(flags["is_last_in_event"].to_numpy(), flags["is_snapshot"].to_numpy())
        self.ts_recv_ns = flags["ts_recv_ns"].to_numpy()[self.is_real]
        self.row_count = len(self.ts_recv_ns)
        self.snapshot_row_count = len(self.is_real) - self.row_count
        if np.any(self.ts_recv_ns[1:] < self.ts_recv_ns[:-1]):
            raise ValueError("ts_recv goes back in time in " + str(mbo_path))
        self.states = BookStateIndex(state_path)
        self.message_reader = self.open_messages(MESSAGE_COLUMNS)
        self.place_reader = RowReader(queue_path, ["event_index"] + PLACE_COLUMNS, batch_rows)

    def open_messages(self, columns):
        """Opens a new reader on the real messages, from the start of the session."""
        return RowReader(self.mbo_path, columns, self.batch_rows, self.is_real)

    def read_block(self, row_count):
        """Reads the next real messages. Returns one NumPy array per column."""
        table = self.message_reader.read(row_count)
        block = {
            "event_index": table["event_index"].to_numpy(),
            "ts_recv_ns": table["ts_recv_ns"].to_numpy(),
            "ts_event_ns": table["ts_event_ns"].to_numpy(),
            "action": to_codes(table["action"], ACTION_CODES),
            "side": to_codes(table["side"], SIDE_CODES),
            "price_ticks": table["price_ticks"].fill_null(NO_VALUE).to_numpy(),
            "size": table["size"].to_numpy(),
            "order_id": table["order_id"].to_numpy(),
            "is_last_in_event": table["is_last_in_event"].to_numpy(),
        }
        self._add_places(block)
        return block

    def _add_places(self, block):
        """Adds the queue positions. Only the messages A, C, M and F have one."""
        codes = [ACTION_CODES[action] for action in ACTIONS_WITH_PLACE]
        has_place = np.isin(block["action"], codes)
        places = self.place_reader.read(int(np.count_nonzero(has_place)))
        if not np.array_equal(places["event_index"].to_numpy(), block["event_index"][has_place]):
            raise ValueError("queue_position and mbo do not have the same messages for " + self.symbol)
        for name in PLACE_COLUMNS:
            values = np.full(len(has_place), NO_VALUE, dtype=np.int32)
            values[has_place] = places[name].to_numpy()
            block[name] = values
