"""Reads the merged file again and checks every row.

The checks use the file on the disk, not the memory of the merge.
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.events.market_stream import to_codes
from src.events.merged_schema import ACTION_CODES, NO_STATE, NO_VALUE, SIDE_CODES, state_column
from src.events.stream_merge import distance_to_best

PROBLEM_NAMES = [
    "wrong_row_count",          # rows != real messages of all the markets
    "time_goes_back",           # ts_recv smaller than on the row before
    "different_from_source",    # event_index or ts_recv not equal to the mbo file, in order
    "future_pointers",          # state not known yet at this row
    "old_pointers",             # a more recent state was already known
    "distance_errors",          # A: distance from the pointer != distance of phase 3
]
COLUMNS = ["ts_recv_ns", "symbol", "event_index", "action", "side", "price_ticks",
           "is_last_in_event", "distance_ticks"]


def count(condition):
    """Number of True values."""
    return int(np.count_nonzero(condition))


class MergeChecks:
    """Counters of one session."""

    def __init__(self, streams):
        self.streams = streams
        self.problems = {name: 0 for name in PROBLEM_NAMES}
        self.row_count = 0
        self.shared_instants = 0        # same ts_recv in two markets
        self.switches_inside_event = 0  # the market changes before the event is finished
        self.rows_without_state = {stream.name: 0 for stream in streams}
        self.previous_row = None

    def run(self, path, batch_rows):
        """Checks the whole file."""
        columns = COLUMNS + [state_column(stream.name) for stream in self.streams]
        codes = {stream.symbol: code for code, stream in enumerate(self.streams)}
        sources = [stream.open_messages(["event_index", "ts_recv_ns"]) for stream in self.streams]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=columns):
            block = self._read_block(batch, codes)
            self._check_order(block)
            for market_code, stream in enumerate(self.streams):
                is_own = block["symbol"] == market_code
                self._check_source(block, is_own, sources[market_code])
                self._check_pointers(block, is_own, stream)
                self._check_distances(block, is_own, stream)
        expected = sum(stream.row_count for stream in self.streams)
        self.problems["wrong_row_count"] = abs(self.row_count - expected)

    def problem_count(self):
        """0 when everything is right."""
        return sum(self.problems.values())

    def _read_block(self, batch, codes):
        """Turns one batch into NumPy arrays."""
        table = pa.Table.from_batches([batch])
        block = {}
        for name in table.column_names:
            if name == "symbol":
                block[name] = to_codes(table[name], codes)
            elif name == "action":
                block[name] = to_codes(table[name], ACTION_CODES)
            elif name == "side":
                block[name] = to_codes(table[name], SIDE_CODES)
            elif name == "price_ticks" or name == "distance_ticks":
                block[name] = table[name].fill_null(NO_VALUE).to_numpy()
            else:
                block[name] = table[name].to_numpy()
        return block

    def _check_order(self, block):
        """Time, equal times and changes of market, with the last row of the previous batch."""
        names = ["ts_recv_ns", "symbol", "is_last_in_event"]
        columns = {}
        for name in names:
            if self.previous_row is None:
                columns[name] = block[name]
            else:
                columns[name] = np.concatenate([self.previous_row[name], block[name]])
        times = columns["ts_recv_ns"]
        is_switch = columns["symbol"][1:] != columns["symbol"][:-1]
        self.problems["time_goes_back"] += count(times[1:] < times[:-1])
        self.shared_instants += count(is_switch & (times[1:] == times[:-1]))
        self.switches_inside_event += count(is_switch & ~columns["is_last_in_event"][:-1])
        self.row_count += len(block["ts_recv_ns"])
        self.previous_row = {name: columns[name][-1:] for name in names}

    def _check_source(self, block, is_own, source):
        """The rows of one market must be the real messages of its mbo file, in the same order."""
        expected = source.read(count(is_own))
        is_different = np.zeros(count(is_own), dtype=bool)
        for name in ["event_index", "ts_recv_ns"]:
            is_different |= expected[name].to_numpy() != block[name][is_own]
        self.problems["different_from_source"] += count(is_different)

    def _check_pointers(self, block, is_own, stream):
        """The pointed state is known before the row, and the next state is not."""
        rows = block[state_column(stream.name)]
        self.rows_without_state[stream.name] += count(rows == NO_STATE)
        self._compare_keys(stream.states.event_index, rows[is_own], block["event_index"][is_own])
        self._compare_keys(stream.states.ts_recv_ns, rows[~is_own], block["ts_recv_ns"][~is_own])

    def _compare_keys(self, state_keys, rows, row_keys):
        """Correct when: key of the state < key of the row <= key of the next state."""
        lowest = np.iinfo(np.int64).min
        highest = np.iinfo(np.int64).max
        keys = np.concatenate([[lowest], state_keys, [highest]])
        self.problems["future_pointers"] += count(keys[rows + 1] >= row_keys)
        self.problems["old_pointers"] += count(keys[rows + 2] < row_keys)

    def _check_distances(self, block, is_own, stream):
        """For each new order, the pointed book must give the distance written in phase 3."""
        is_add = is_own & (block["action"] == ACTION_CODES["A"])
        own_rows = block[state_column(stream.name)][is_add]
        distance = distance_to_best(stream.states, own_rows, block["side"][is_add], block["price_ticks"][is_add])
        is_known = distance != NO_VALUE
        self.problems["distance_errors"] += count(is_known & (distance != block["distance_ticks"][is_add]))
