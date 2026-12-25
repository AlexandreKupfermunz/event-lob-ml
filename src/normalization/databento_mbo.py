"""Databento MBO (DBN) -> Parquet, one file per CME session.

Everything is done block by block: the whole week never sits in memory.
Rows are never sorted, never deleted, never merged. `event_index` keeps the file order.
"""

import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.calendars import cme_sessions
from src.normalization import mbo_schema
from src.normalization.quality import SessionQuality

# These columns grow slowly: storing the differences makes the files much smaller.
DELTA_COLUMNS = ["event_index", "ts_event_ns", "ts_recv_ns", "sequence", "order_id"]
DICTIONARY_COLUMNS = ["venue", "symbol", "action", "side", "instrument_id", "size", "flags", "price_ticks"]


def find_safe_cut(rows):
    """Finds where a block can be cut without breaking a CME event or a packet.

    Returns the number of rows to keep. 0 means that no safe cut exists.
    """
    is_last = (rows["flags"][:-1] & mbo_schema.FLAG_LAST) != 0
    packet_changes = rows["sequence"][1:] != rows["sequence"][:-1]
    safe_rows = np.flatnonzero(is_last & packet_changes)
    if len(safe_rows) == 0:
        return 0
    return int(safe_rows[-1]) + 1


def align_blocks(raw_blocks):
    """Moves the end of each block to a safe cut. The rest goes to the next block."""
    waiting_rows = None
    for raw_block in raw_blocks:
        if waiting_rows is None:
            rows = raw_block
        else:
            rows = np.concatenate([waiting_rows, raw_block])
        cut = find_safe_cut(rows)
        waiting_rows = rows[cut:].copy()
        if cut > 0:
            yield rows[:cut]
    if waiting_rows is not None and len(waiting_rows) > 0:
        yield waiting_rows


def convert_prices(rows, tick_size):
    """Converts fixed-point prices to whole ticks.

    Returns (ticks, is_missing). Stops the program if a price is not on a tick,
    or if an order or a trade has no price: a rounded price would hide a real problem.
    """
    raw_prices = rows["price"]
    is_missing = raw_prices == mbo_schema.UNDEFINED_PRICE
    may_be_missing = np.isin(rows["action"], mbo_schema.ACTIONS_WITHOUT_PRICE)
    if np.any(is_missing & ~may_be_missing):
        raise ValueError("An order or a trade has no price")

    units_per_tick = int(round(tick_size * mbo_schema.PRICE_UNITS_PER_POINT))
    known_prices = np.where(is_missing, 0, raw_prices)
    off_tick = known_prices % units_per_tick != 0
    if np.any(off_tick):
        first_bad = int(np.flatnonzero(off_tick)[0])
        bad_price = raw_prices[first_bad] / mbo_schema.PRICE_UNITS_PER_POINT
        raise ValueError("Price not on a tick: " + str(bad_price) + " with tick size " + str(tick_size))
    ticks = (known_prices // units_per_tick).astype(np.int32)
    return ticks, is_missing


def encode_letters(letters, names):
    """Turns a column of single letters into an Arrow dictionary column."""
    codes = np.full(len(letters), -1, dtype=np.int8)
    for code, name in enumerate(names):
        codes[letters == name.encode()] = code
    if np.any(codes < 0):
        unknown = np.unique(letters[codes < 0]).tolist()
        raise ValueError("Unknown letters: " + str(unknown))
    return pa.DictionaryArray.from_arrays(pa.array(codes), pa.array(names))


def constant_column(value, row_count):
    """Builds a column that has the same text in every row."""
    codes = np.zeros(row_count, dtype=np.int8)
    return pa.DictionaryArray.from_arrays(pa.array(codes), pa.array([value]))


def convert_block(rows, first_index, tick_size, venue, symbol):
    """Converts raw rows to an Arrow table with the unified schema. Same rows, same order."""
    row_count = len(rows)
    ticks, is_missing = convert_prices(rows, tick_size)
    columns = {
        "event_index": np.arange(first_index, first_index + row_count, dtype=np.int64),
        "ts_event_ns": rows["ts_event"].astype(np.int64),
        "ts_recv_ns": rows["ts_recv"].astype(np.int64),
        "sequence": rows["sequence"].copy(),
        "venue": constant_column(venue, row_count),
        "symbol": constant_column(symbol, row_count),
        "instrument_id": rows["instrument_id"].copy(),
        "action": encode_letters(rows["action"], mbo_schema.ACTION_NAMES),
        "side": encode_letters(rows["side"], mbo_schema.SIDE_NAMES),
        "price_ticks": pa.array(ticks, mask=is_missing),
        "size": rows["size"].copy(),
        "order_id": rows["order_id"].copy(),
        "flags": rows["flags"].copy(),
        "is_last_in_event": (rows["flags"] & mbo_schema.FLAG_LAST) != 0,
        "is_snapshot": (rows["flags"] & mbo_schema.FLAG_SNAPSHOT) != 0,
    }
    return pa.table(columns, schema=mbo_schema.L3_SCHEMA)


class SessionWriter:
    """Writes the Parquet file of one session, block after block.

    The file has a temporary name until it is complete.
    So a file with its final name is never cut in the middle.
    """

    def __init__(self, output_dir, session, tick_size):
        file_name = session.session_date.isoformat() + ".parquet"
        self.final_path = pathlib.Path(output_dir) / file_name
        self.temporary_path = pathlib.Path(output_dir) / (file_name + ".partial")
        metadata = {
            "session_date": session.session_date.isoformat(),
            "open_ns": str(session.open_ns),
            "close_ns": str(session.close_ns),
            "tick_size": str(tick_size),
        }
        self.writer = pq.ParquetWriter(
            self.temporary_path,
            mbo_schema.L3_SCHEMA.with_metadata(metadata),
            compression="zstd",
            use_dictionary=DICTIONARY_COLUMNS,
            column_encoding={name: "DELTA_BINARY_PACKED" for name in DELTA_COLUMNS},
        )

    def write(self, table):
        """Adds one block to the file."""
        self.writer.write_table(table.cast(self.writer.schema))

    def finish(self):
        """Closes the file and gives it its final name."""
        self.writer.close()
        self.temporary_path.replace(self.final_path)


def normalize_blocks(raw_blocks, output_dir, tick_size, venue, symbol, limits, first_index=0):
    """Runs the whole conversion. Returns one SessionQuality per session, in order.

    raw_blocks: iterator of NumPy arrays with the Databento MBO fields.
    first_index: place of the first row in the raw file, when its start is skipped.
    """
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    qualities = []
    writer = None
    current_session = None
    next_index = first_index

    for rows in align_blocks(raw_blocks):
        ts_recv_ns = rows["ts_recv"].astype(np.int64)
        for session, first_row, end_row in cme_sessions.split_by_session(ts_recv_ns):
            if session != current_session:
                if current_session is not None and session.start_ns < current_session.end_ns:
                    raise ValueError("The sessions are not in time order")
                if writer is not None:
                    writer.finish()
                writer = SessionWriter(output_dir, session, tick_size)
                qualities.append(SessionQuality(session, tick_size, limits))
                current_session = session
            part = rows[first_row:end_row]
            writer.write(convert_block(part, next_index, tick_size, venue, symbol))
            qualities[-1].update(part)
            next_index = next_index + len(part)

    if writer is not None:
        writer.finish()
    return qualities


def read_mbo_blocks(mbo_path, chunk_rows):
    """Reads a DBN file block by block."""
    import databento

    store = databento.DBNStore.from_file(mbo_path)
    return store.to_ndarray(count=chunk_rows)


def read_definition(definition_path):
    """Reads the tick size and the instrument id in the definition file."""
    import databento

    rows = databento.DBNStore.from_file(definition_path).to_ndarray()
    tick_sizes = np.unique(rows["min_price_increment"])
    instrument_ids = np.unique(rows["instrument_id"])
    if len(tick_sizes) != 1 or len(instrument_ids) != 1:
        raise ValueError("The definition file must contain exactly one instrument")
    tick_size = int(tick_sizes[0]) / mbo_schema.PRICE_UNITS_PER_POINT
    return tick_size, int(instrument_ids[0])
