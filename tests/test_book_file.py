"""Tests of the 10 levels of the book given to the transformer."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.tokenizer import book_file
from src.tokenizer.book_file import (COLUMN_COUNT, SessionBook, encode_states, list_state_columns, write_book)
from src.tokenizer.fields import FIELD_COLUMNS
from src.tokenizer.token_run import encode_session
from tests.test_tokenizer import NQ_STATES, build_example_vocabulary, write_example


def make_columns(count):
    """Empty books, with every column."""
    return {name: np.zeros(count, dtype=np.int32) for name in list_state_columns()}


def write_full_states(folder):
    """The NQ states of the small session with all their columns. Level 1 of the bid is 7 ticks behind."""
    columns = make_columns(len(NQ_STATES))
    columns["event_index"] = np.array([state[0] for state in NQ_STATES], dtype=np.int64)
    for row, (_, bid, bid_size, ask, ask_size) in enumerate(NQ_STATES):
        for side, price, size in [("bid", bid, bid_size), ("ask", ask, ask_size)]:
            columns[side + "_price_0"][row] = price
            columns[side + "_size_0"][row] = size
            columns[side + "_count_0"][row] = min(size, 1)
        columns["bid_price_1"][row] = bid - 7
        columns["bid_size_1"][row] = 300
        columns["bid_count_1"][row] = 4
    pq.write_table(pa.table(columns), folder / "nq.parquet")


def test_levels_have_no_absolute_price():
    """Distances from the best price of the same side, empty levels at 0, large values cut at 255."""
    columns = make_columns(2)
    columns["bid_price_0"][:] = [100, 50_100]
    columns["bid_price_3"][:] = [96, 50_096]
    columns["ask_price_0"][:] = [102, 50_102]
    columns["ask_price_9"][:] = [900, 50_900]
    for name in ["bid_size_0", "bid_size_3", "ask_size_0", "ask_size_9"]:
        columns[name][:] = 5
    encoded = encode_states(columns)
    names = list_state_columns()
    assert encoded.shape == (2, COLUMN_COUNT)
    assert np.array_equal(encoded[0], encoded[1])
    assert encoded[0, names.index("bid_price_3")] == 4
    assert encoded[0, names.index("ask_price_9")] == 255
    assert encoded[0, names.index("bid_price_1")] == 0          # empty level, although its price is 0
    columns["bid_price_3"][:] = [101, 50_101]
    with pytest.raises(ValueError):
        encode_states(columns)


def write_small_book(tmp_path):
    """Writes the book of the small session of the tokenizer tests."""
    session = write_example(tmp_path)
    vocabulary = build_example_vocabulary(session)
    tokens = encode_session(session, vocabulary)
    write_full_states(tmp_path)
    write_book(tmp_path / "books", "day", session, 0, tokens, vocabulary, "abc")
    return session, vocabulary, tokens


def test_a_message_has_the_book_after_it(tmp_path, monkeypatch):
    """A message in the middle of an event keeps the book before the event. ES messages have no NQ book."""
    monkeypatch.setattr(book_file, "BATCH_ROWS", 3)
    _, _, tokens = write_small_book(tmp_path)
    book = SessionBook(tmp_path / "books", "day", "NQ", len(tokens))
    values = book.read(np.arange(len(tokens)))
    # [SESSION_START], A, A, (ES), T, F, (ES), M, M, N
    assert values[:, 0].tolist() == [0, 2, 2, 0, 2, 2, 0, 2, 2, 2]
    assert values[:, 10].tolist() == [0, 0, 5, 0, 5, 5, 0, 2, 6, 6]
    assert values[1, 1] == 255 and values[1, 41] == 7 and values[1, 21] == 4
    assert np.array_equal(book.read(np.array([4, 7, 8])), values[[4, 7, 8]])
    assert not list((tmp_path / "books").glob("*.partial"))


def test_a_book_that_does_not_agree_is_refused(tmp_path):
    """Other best sizes than in the tokens, another market, other tokens."""
    session, vocabulary, tokens = write_small_book(tmp_path)
    with pytest.raises(ValueError):
        SessionBook(tmp_path / "books", "day", "ES", len(tokens))
    with pytest.raises(ValueError):
        SessionBook(tmp_path / "books", "day", "NQ", len(tokens) + 1)
    wrong = tokens.copy()
    wrong[5, FIELD_COLUMNS["best_ask_size"]] += 1
    with pytest.raises(ValueError):
        write_book(tmp_path / "other", "day", session, 0, wrong, vocabulary, "abc")
    assert not (tmp_path / "other" / "day.json").exists()


def test_a_complete_session_is_recognized(tmp_path):
    """Only with the same merged file."""
    write_small_book(tmp_path)
    assert book_file.is_complete(tmp_path / "books", "day", "abc")
    assert not book_file.is_complete(tmp_path / "books", "day", "other")
    assert not book_file.is_complete(tmp_path / "books", "another day", "abc")
    assert json.loads((tmp_path / "books" / "day.json").read_text())["state_count"] == len(NQ_STATES) + 1
