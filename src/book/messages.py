"""Reads the normalized Parquet files and groups the messages into CME events.

The book is only consistent after the last message of an event (F_LAST).
So the rest of the code works with whole events, never with half of one.
"""

import collections

import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = ["event_index", "ts_recv_ns", "action", "side", "price_ticks", "size", "order_id",
           "is_last_in_event", "is_snapshot"]

Message = collections.namedtuple(
    "Message",
    ["event_index", "ts_ns", "action", "side", "price", "size", "order_id", "is_last", "is_snapshot"],
)


def to_list(column):
    """Turns one Arrow column into a list. Letters are decoded, a missing price is None."""
    if pa.types.is_dictionary(column.type):
        column = column.cast(pa.string())
    return column.to_pylist()


def read_messages(path, block_rows):
    """Yields the messages of one file, in file order. Only one block sits in memory."""
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=block_rows, columns=COLUMNS):
        columns = []
        for name in COLUMNS:
            columns.append(to_list(batch.column(name)))
        for values in zip(*columns):
            yield Message._make(values)


def group_events(messages):
    """Yields one list of messages per CME event."""
    event = []
    for message in messages:
        event.append(message)
        if message.is_last:
            yield event
            event = []
    if len(event) > 0:
        raise ValueError("The file stops in the middle of an event")


def read_events(path, block_rows):
    """Yields the CME events of one session file, in order."""
    return group_events(read_messages(path, block_rows))


def read_session_metadata(path):
    """Reads what phase 2 wrote in the file: session date, open and close (UTC ns), tick size."""
    metadata = pq.read_schema(path).metadata
    return {
        "session_date": metadata[b"session_date"].decode(),
        "open_ns": int(metadata[b"open_ns"]),
        "close_ns": int(metadata[b"close_ns"]),
        "tick_size": float(metadata[b"tick_size"]),
    }
