"""Columns of the merged NQ + ES file (CLAUDE.md, section 4)."""

import numpy as np
import pyarrow as pa

from src.normalization.mbo_schema import ACTION_NAMES, SIDE_NAMES

# In memory, an int32 value that does not exist has this value. In the file, it is null.
NO_VALUE = np.iinfo(np.int32).min
# A pointer with this value: this session file has no book state yet.
NO_STATE = -1

ACTION_CODES = {name: code for code, name in enumerate(ACTION_NAMES)}
SIDE_CODES = {name: code for code, name in enumerate(SIDE_NAMES)}

LETTER_TYPE = pa.dictionary(pa.int8(), pa.string())

MESSAGE_FIELDS = [
    ("ts_recv_ns", pa.int64()),             # sort key of the file, UTC
    ("symbol", LETTER_TYPE),
    ("event_index", pa.int64()),            # unique inside one symbol only
    ("ts_event_ns", pa.int64()),            # CME matching engine, UTC
    ("action", LETTER_TYPE),
    ("side", LETTER_TYPE),
    ("price_ticks", pa.int32()),            # null for actions R and N
    ("size", pa.uint32()),
    ("order_id", pa.uint64()),
    ("is_last_in_event", pa.bool_()),
    ("distance_ticks", pa.int32()),         # A, C, M, F: place of the order before the event
    ("new_distance_ticks", pa.int32()),     # M only: distance of the NEW price
    ("orders_ahead", pa.int32()),           # A, C, M, F. -1 = the order was not in the book
    ("contracts_ahead", pa.int32()),        # A, C, M, F. -1 = the order was not in the book
]

DELTA_COLUMNS = ["ts_recv_ns", "event_index", "ts_event_ns", "order_id"]


def state_column(market_name):
    """Name of the pointer to the book states of one market: `nq_state_row`."""
    return market_name + "_state_row"


def build_schema(market_names):
    """Message columns, then one pointer per market."""
    fields = list(MESSAGE_FIELDS)
    for market_name in market_names:
        fields.append((state_column(market_name), pa.int32()))
    return pa.schema(fields)
