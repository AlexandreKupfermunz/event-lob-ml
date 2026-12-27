"""The 10 visible levels of the book, ready for the transformer. NQ or ES alone, one folder per market.

<date>.states.npy   uint8, one row per book state. Row 0 = no book yet (only zeros)
<date>.rows.npy     int32, one number per token of the token file: the row of its book state
<date>.json         market, number of rows, sha256 of the merged file

60 columns: 20 sizes, 20 numbers of orders, 20 distances. In each group: bid levels 0 to 9, then ask levels 0 to 9.
Distance = ticks from the best price of the same side, so there is no absolute price. An empty level = 0, 0, 0.
A number above 255 becomes 255. Nothing is fitted on the data.

The book of a message is the one AFTER it, as for the other fields of a token: the new book when the message
closes its event, and the book before the event for the other messages. So it never shows the future.
"""

import json
import pathlib

import numpy as np
import pyarrow.parquet as pq

from src.calendars.contracts import fill_contracts
from src.events.merged_schema import NO_STATE, NO_VALUE
from src.tokenizer.fields import FIELD_COLUMNS
from src.tokenizer.session_data import MarketBook
from src.tokenizer.token_file import write_array

LEVEL_COUNT = 10
SIDES = ["bid", "ask"]
GROUPS = ["size", "count", "price"]
COLUMN_COUNT = len(GROUPS) * len(SIDES) * LEVEL_COUNT
LARGEST_VALUE = 255
BATCH_ROWS = 1_000_000


def build_paths(folder, session_name):
    """Paths of the three files of a session."""
    folder = pathlib.Path(folder)
    return {"states": folder / (session_name + ".states.npy"), "rows": folder / (session_name + ".rows.npy"),
            "metadata": folder / (session_name + ".json")}


def list_state_columns():
    """Columns of the `book_state` file, in the order of the 60 columns."""
    return [side + "_" + group + "_" + str(level) for group in GROUPS for side in SIDES
            for level in range(LEVEL_COUNT)]


def encode_states(columns):
    """columns: name -> values of some book states. Returns [state, 60], uint8."""
    names = list_state_columns()
    encoded = np.zeros((len(columns[names[0]]), COLUMN_COUNT), dtype=np.uint8)
    for place, name in enumerate(names):
        side, group, level = name.split("_")
        values = columns[name]
        if group == "price":
            if side == "bid":
                values = columns["bid_price_0"] - values
            else:
                values = values - columns["ask_price_0"]
            values = np.where(columns[side + "_size_" + level] == 0, 0, values)
        if np.min(values, initial=0) < 0:
            raise ValueError("A negative value in " + name)
        encoded[:, place] = np.minimum(values, LARGEST_VALUE)
    return encoded


def write_states(state_path, path):
    """Writes the states part by part. The name is temporary until the file is complete. Returns their number."""
    source = pq.ParquetFile(state_path)
    row_count = source.metadata.num_rows + 1
    temporary_path = pathlib.Path(str(path) + ".partial")
    states = np.lib.format.open_memmap(temporary_path, mode="w+", dtype=np.uint8, shape=(row_count, COLUMN_COUNT))
    states[0] = 0
    first = 1
    for batch in source.iter_batches(BATCH_ROWS, columns=list_state_columns()):
        columns = {name: batch.column(name).to_numpy() for name in batch.schema.names}
        states[first:first + batch.num_rows] = encode_states(columns)
        first += batch.num_rows
    if first != row_count:
        raise ValueError("Some book states are missing: " + str(state_path))
    states.flush()
    del states
    temporary_path.replace(path)
    return row_count


def find_token_states(session, market_code):
    """Row of the book of each token of the file. 0 = no book yet, or a message of the other market."""
    book = MarketBook(session, market_code)
    token_states = np.zeros(session.row_count + 1, dtype=np.int32)      # the first token is [SESSION_START]
    token_states[book.rows + 1] = np.where(book.after == NO_STATE, 0, book.after + 1)
    return token_states


def check_with_tokens(states, token_states, tokens, vocabulary, market_code):
    """The best sizes of the book must give the same numbers as in the token file, for every message."""
    markets = tokens[:, FIELD_COLUMNS["market"]]
    rows = np.flatnonzero(markets == vocabulary.category_id("market", vocabulary.market_names[market_code]))
    for field, column in [("best_bid_size", 0), ("best_ask_size", LEVEL_COUNT)]:
        sizes = np.asarray(states[:, column]).astype(np.int32)[token_states[rows]]
        sizes[sizes == 0] = NO_VALUE
        expected = vocabulary.encode(field, sizes, np.full(len(rows), market_code))
        if not np.array_equal(expected, tokens[rows, FIELD_COLUMNS[field]]):
            raise ValueError("The book and the tokens do not agree: " + field)


def is_complete(folder, session_name, merged_sha256):
    """True if the session is already written, from the same merged file."""
    path = build_paths(folder, session_name)["metadata"]
    if not path.exists():
        return False
    return json.loads(path.read_text(encoding="utf-8"))["merged_sha256"] == merged_sha256


def write_book(folder, session_name, session, market_code, tokens, vocabulary, merged_sha256):
    """Writes the three files of a session. The metadata comes last: without it, the session is not complete."""
    paths = build_paths(folder, session_name)
    paths["states"].parent.mkdir(parents=True, exist_ok=True)
    state_count = write_states(session.state_paths[market_code], paths["states"])
    token_states = find_token_states(session, market_code)
    if len(token_states) != len(tokens):
        raise ValueError("The merged file and the tokens do not have the same messages: " + session_name)
    check_with_tokens(np.load(paths["states"], mmap_mode="r"), token_states, tokens, vocabulary, market_code)
    write_array(paths["rows"], token_states)
    content = {"session_date": session_name, "market": vocabulary.market_names[market_code],
               "state_count": state_count, "token_count": len(tokens), "merged_sha256": merged_sha256}
    paths["metadata"].write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


class SessionBook:
    """Reads the book of some messages, without loading the files."""

    def __init__(self, folder, session_name, market_name, token_count):
        paths = build_paths(fill_contracts(folder, session_name), session_name)
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        if metadata["market"] != market_name:
            raise ValueError("This book is not the one of " + market_name)
        if metadata["token_count"] != token_count:
            raise ValueError("This book was made for other tokens: " + session_name)
        self.states = np.load(paths["states"], mmap_mode="r")
        self.token_states = np.load(paths["rows"], mmap_mode="r")

    def read(self, token_rows):
        """Book of each token: [message, 60], uint8. token_rows: in order, as in a sequence."""
        places = np.asarray(self.token_states[token_rows])
        first = places.min()
        block = np.asarray(self.states[first:places.max() + 1])
        return block[places - first]
