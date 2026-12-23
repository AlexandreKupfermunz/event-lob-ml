"""Label files: one per market and session, one row per decision, horizon and barrier width.

A feature of a decision can only use messages with `ts_recv_ns` <= `decision_ts_ns`.
Every column after `barrier_ticks` comes from the future: never use it as a feature.
"""

import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    # Known at the decision.
    ("decision_ts_ns", pa.int64()),
    ("horizon_seconds", pa.int32()),
    ("barrier_multiple", pa.float32()),
    ("mid_ticks", pa.float64()),
    ("spread_ticks", pa.float32()),
    ("expected_move_ticks", pa.float32()),
    ("barrier_ticks", pa.float32()),
    # From the future.
    ("label", pa.int8()),                      # 1 up, -1 down, 0 neither
    ("exit_ts_ns", pa.int64()),                # touch of a barrier, or end of the horizon
    ("exit_move_ticks", pa.float32()),
    ("exit_spread_ticks", pa.float32()),
    ("end_move_ticks", pa.float32()),          # move at the end of the horizon
    ("future_volatility_ticks", pa.float32()),
])


def to_table(decisions, barrier_multiple, labels):
    """Builds the rows of one horizon and one barrier width."""
    row_count = len(decisions.times_ns)
    columns = {
        "decision_ts_ns": decisions.times_ns,
        "horizon_seconds": np.full(row_count, decisions.horizon_seconds),
        "barrier_multiple": np.full(row_count, barrier_multiple),
        "mid_ticks": decisions.mids,
        "spread_ticks": decisions.spreads,
        "expected_move_ticks": decisions.expected_moves,
        "end_move_ticks": decisions.end_moves,
        "future_volatility_ticks": decisions.future_volatility,
    }
    columns.update(labels)
    arrays = []
    for field in SCHEMA:
        arrays.append(pa.array(columns[field.name]).cast(field.type, safe=False))
    return pa.Table.from_arrays(arrays, schema=SCHEMA)


def write_label_file(path, tables, metadata):
    """Writes the file of one session. The name is temporary until it is complete."""
    final_path = pathlib.Path(path)
    temporary_path = pathlib.Path(str(path) + ".partial")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    text_metadata = {}
    for name, value in metadata.items():
        text_metadata[name] = str(value)
    table = pa.concat_tables(tables).replace_schema_metadata(text_metadata)
    pq.write_table(table, temporary_path, compression="zstd")
    temporary_path.replace(final_path)
