"""Unified L3 event schema (CLAUDE.md, section 4) and Databento constants."""

import pyarrow as pa

# Databento flags (one bit each).
FLAG_LAST = 128              # last message of a CME event: the book is consistent
FLAG_SNAPSHOT = 32           # message from a book snapshot, not a real market event

# Databento fixed-point prices: 1 unit = 1e-9 point.
PRICE_UNITS_PER_POINT = 1_000_000_000
UNDEFINED_PRICE = 9223372036854775807

# Only these actions change the book. See CLAUDE.md, section 3.4.
BOOK_ACTIONS = [b"A", b"C", b"M", b"R"]
# These actions are normal without a price.
ACTIONS_WITHOUT_PRICE = [b"R", b"N"]

L3_SCHEMA = pa.schema([
    ("event_index", pa.int64()),            # row number in the raw file, from 0
    ("ts_event_ns", pa.int64()),            # CME matching engine, UTC
    ("ts_recv_ns", pa.int64()),             # received by Databento, UTC
    ("sequence", pa.uint32()),
    ("venue", pa.dictionary(pa.int8(), pa.string())),
    ("symbol", pa.dictionary(pa.int8(), pa.string())),
    ("instrument_id", pa.uint32()),
    ("action", pa.dictionary(pa.int8(), pa.string())),
    ("side", pa.dictionary(pa.int8(), pa.string())),
    ("price_ticks", pa.int32()),            # null for actions R and N
    ("size", pa.uint32()),
    ("order_id", pa.uint64()),
    ("flags", pa.uint8()),                  # raw Databento flags, kept as they are
    ("is_last_in_event", pa.bool_()),
    ("is_snapshot", pa.bool_()),
])

ACTION_NAMES = ["A", "C", "M", "R", "T", "F", "N"]
SIDE_NAMES = ["A", "B", "N"]
