"""Writes the merged file, and protects its pointers.

A pointer is only right for the exact `book_state` file that was used for the merge.
So the sha256 of these files is written in the merged file. Call `verify_state_files`
before using the pointers: a wrong file gives an error, not a wrong book.
"""

import json
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq

from src.events import merged_schema
from src.ingestion.databento_download import compute_sha256
from src.normalization.mbo_schema import ACTION_NAMES, SIDE_NAMES

STATE_FILES_KEY = b"state_files"
NULLABLE_COLUMNS = ["price_ticks", "distance_ticks", "new_distance_ticks", "orders_ahead", "contracts_ahead"]
ROWS_PER_GROUP = 500_000


def describe_state_files(streams):
    """Fingerprint and number of rows of each `book_state` file."""
    description = {}
    for stream in streams:
        description[stream.name] = {
            "symbol": stream.symbol,
            "rows": len(stream.states.event_index),
            "sha256": compute_sha256(stream.state_path),
        }
    return description


def verify_state_files(merged_path, state_paths):
    """Raises an error if a `book_state` file is not the one used for the merge.

    state_paths: market name -> path, for example {"nq": ..., "es": ...}.
    """
    description = json.loads(pq.read_schema(merged_path).metadata[STATE_FILES_KEY])
    if set(state_paths) != set(description):
        raise ValueError("Expected the book states of: " + ", ".join(sorted(description)))
    for name, path in state_paths.items():
        if compute_sha256(path) != description[name]["sha256"]:
            raise ValueError("book_state changed since the merge, run the merge again: " + str(path))


def to_arrow_table(block, schema, symbols):
    """Converts one merged block to an Arrow table with the final types."""
    names_by_column = {"symbol": symbols, "action": ACTION_NAMES, "side": SIDE_NAMES}
    columns = []
    for field in schema:
        values = block[field.name]
        if field.name in names_by_column:
            names = pa.array(names_by_column[field.name])
            columns.append(pa.DictionaryArray.from_arrays(pa.array(values), names))
        elif field.name in NULLABLE_COLUMNS:
            columns.append(pa.array(values, mask=values == merged_schema.NO_VALUE))
        else:
            columns.append(pa.array(values))
    return pa.Table.from_arrays(columns, schema=schema)


class MergedFileWriter:
    """Writes the merged file of one session. The name is temporary until it is complete."""

    def __init__(self, path, streams, session_metadata):
        self.final_path = pathlib.Path(path)
        self.temporary_path = pathlib.Path(str(path) + ".partial")
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        market_names = [stream.name for stream in streams]
        self.symbols = [stream.symbol for stream in streams]
        metadata = {STATE_FILES_KEY: json.dumps(describe_state_files(streams))}
        for name, value in session_metadata.items():
            metadata[name] = str(value)
        self.schema = merged_schema.build_schema(market_names).with_metadata(metadata)
        delta_columns = list(merged_schema.DELTA_COLUMNS)
        for market_name in market_names:
            delta_columns.append(merged_schema.state_column(market_name))
        other_columns = [name for name in self.schema.names if name not in delta_columns]
        self.writer = pq.ParquetWriter(
            self.temporary_path, self.schema, compression="zstd", use_dictionary=other_columns,
            column_encoding={name: "DELTA_BINARY_PACKED" for name in delta_columns},
        )

    def write(self, block):
        """Adds one merged block."""
        table = to_arrow_table(block, self.schema, self.symbols)
        self.writer.write_table(table, row_group_size=ROWS_PER_GROUP)

    def finish(self):
        """Closes the file and gives it its final name."""
        self.writer.close()
        self.temporary_path.replace(self.final_path)
