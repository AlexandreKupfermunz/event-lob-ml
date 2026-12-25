"""Token files of one session.

<date>.tokens.npy   uint8, one row per token, one column per field (order of FIELD_NAMES)
<date>.times.npy    int64, ts_recv_ns of each token
<date>.json         vocabulary, sources and number of tokens

The first token is [SESSION_START]. So token `i` is row `i - 1` of the merged file.
"""

import json
import pathlib

import numpy as np

from src.calendars.contracts import fill_contracts
from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES, NONE_ID, SESSION_START
from src.tokenizer.vocabulary import vocabulary_fingerprint


def build_paths(folder, session_name):
    """Paths of the three files of a session."""
    folder = pathlib.Path(folder)
    return {
        "tokens": folder / (session_name + ".tokens.npy"),
        "times": folder / (session_name + ".times.npy"),
        "metadata": folder / (session_name + ".json"),
    }


def create_tokens(row_count, vocabulary):
    """Empty tokens of a session, with [SESSION_START] in the first row."""
    tokens = np.full((row_count + 1, len(FIELD_NAMES)), NONE_ID, dtype=np.uint8)
    tokens[0, FIELD_COLUMNS["action"]] = vocabulary.category_id("action", SESSION_START)
    return tokens


def add_start_time(ts_ns):
    """The first token has the time of the first message."""
    return np.concatenate([ts_ns[:1], ts_ns])


def write_array(path, array):
    """Writes an array. The name is temporary until the file is complete."""
    temporary_path = pathlib.Path(str(path) + ".partial")
    with open(temporary_path, "wb") as handle:
        np.save(handle, array)
    temporary_path.replace(path)


def write_session(folder, session_name, tokens, times, metadata):
    """Writes the three files. The metadata file comes last: without it, the session is not complete."""
    paths = build_paths(folder, session_name)
    paths["tokens"].parent.mkdir(parents=True, exist_ok=True)
    write_array(paths["tokens"], tokens)
    write_array(paths["times"], times)
    content = dict(metadata)
    content["token_count"] = len(tokens)
    content["fields"] = FIELD_NAMES
    paths["metadata"].write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


def open_session(folder, session_name, vocabulary_path):
    """Opens the tokens and the times without loading them. Checks that the vocabulary is the right one.

    folder: can contain {contracts}, when the sessions have different contracts.
    """
    paths = build_paths(fill_contracts(folder, session_name), session_name)
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    if metadata["vocabulary_sha256"] != vocabulary_fingerprint(vocabulary_path):
        raise ValueError("These tokens were written with another vocabulary: " + session_name)
    if metadata["fields"] != FIELD_NAMES:
        raise ValueError("These tokens have other fields: " + session_name)
    tokens = np.load(paths["tokens"], mmap_mode="r")
    times = np.load(paths["times"], mmap_mode="r")
    if len(tokens) != metadata["token_count"] or len(times) != metadata["token_count"]:
        raise ValueError("A token file is not complete: " + session_name)
    return tokens, times


def is_market_row(market_ids, vocabulary, market_name):
    """True for the messages of one market, and for the special tokens."""
    is_special = market_ids == NONE_ID
    return is_special | (market_ids == vocabulary.category_id("market", market_name))


def find_market_rows(tokens, vocabulary, market_name):
    """Rows of one market, with the special tokens. This is the "NQ alone" stream."""
    return np.flatnonzero(is_market_row(tokens[:, FIELD_COLUMNS["market"]], vocabulary, market_name))
