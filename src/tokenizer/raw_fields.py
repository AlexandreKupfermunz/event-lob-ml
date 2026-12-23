"""Computes the raw value of every field, before the groups.

`iterate_fields` gives one field at a time: the memory of a field is free before the next one.
A raw value is a whole number. NO_VALUE = the message has no value for this field.
"""

import numpy as np

from src.events.merged_schema import ACTION_NAMES, NO_VALUE, SIDE_CODES
from src.tokenizer import book_fields, message_fields
from src.tokenizer.fields import CATEGORIES
from src.tokenizer.session_data import MarketBook, take_states


def compute_action(session):
    """Place of the action in the list of categories."""
    lookup = np.full(len(ACTION_NAMES), NO_VALUE, dtype=np.int32)
    for code, letter in enumerate(ACTION_NAMES):
        if letter in CATEGORIES["action"]:
            lookup[code] = CATEGORIES["action"].index(letter)
    values = lookup[session.action]
    if np.any(values == NO_VALUE):
        raise ValueError("An action of the merged file has no token")
    return values


def compute_side(sides):
    """Place of the side in the list of categories. Side N = no value."""
    lookup = np.full(len(SIDE_CODES), NO_VALUE, dtype=np.int32)
    for letter, code in SIDE_CODES.items():
        if letter in CATEGORIES["side"]:
            lookup[code] = CATEGORIES["side"].index(letter)
    return lookup[sides]


def compute_size(session):
    """Size of the message. An N has no size."""
    size = session.read("size").astype(np.int32)
    size[session.is_action(["N"])] = NO_VALUE
    return size


def compute_orders_ahead(session):
    """Orders ahead in the queue. -1 means that the order was not in the book."""
    orders = session.read("orders_ahead").copy()
    orders[orders < 0] = NO_VALUE
    return orders


def compute_distance(session, sides, books_by_market):
    """Distance of the merged file for A, C, M and F. The one of a T is computed here."""
    distance = session.read("distance_ticks").copy()
    price = session.read("price_ticks")
    is_trade = session.is_action(["T"])
    for book in books_by_market:
        best_bid, best_ask = book.read_quotes()
        is_market_trade = is_trade[book.rows]
        rows = book.rows[is_market_trade]
        before = book.before[is_market_trade]
        distance[rows] = message_fields.compute_trade_distance(
            sides[rows], price[rows], take_states(best_bid, before), take_states(best_ask, before),
        )
    return distance


def compute_book_field(session, books_by_market, name):
    """One field of the book, for all the markets."""
    values = np.full(session.row_count, NO_VALUE, dtype=np.int32)
    for book in books_by_market:
        if name == "best_bid_size":
            market_values = book_fields.compute_best_size(book, "bid")
        elif name == "best_ask_size":
            market_values = book_fields.compute_best_size(book, "ask")
        elif name == "imbalance":
            market_values = book_fields.compute_imbalance(book)
        elif name == "spread":
            best_bid, best_ask = book.read_quotes()
            market_values = book_fields.compute_spread(best_bid, best_ask, book.after)
        elif name == "mid_move":
            best_bid, best_ask = book.read_quotes()
            market_values = book_fields.compute_mid_move(best_bid, best_ask, book.after)
        else:
            raise ValueError("Unknown field of the book: " + name)
        values[book.rows] = market_values
    return values


def iterate_fields(session):
    """Yields (field name, raw values) for every field."""
    market_count = len(session.state_paths)
    ts_ns = session.read("ts_recv_ns")
    yield "market", session.market.astype(np.int32)
    yield "action", compute_action(session)
    yield "size", compute_size(session)
    yield "orders_ahead", compute_orders_ahead(session)
    yield "new_distance", session.read("new_distance_ticks")
    yield "is_last_in_event", session.read("is_last_in_event").astype(np.int32)
    yield "gap_ns", message_fields.compute_gaps(ts_ns)
    yield "market_gap_ns", message_fields.compute_market_gaps(ts_ns, session.market, market_count)
    yield "minute_of_session", message_fields.compute_minutes(ts_ns, session.open_ns)

    # The orders are sorted twice: keeping the first sorting would need too much memory.
    yield "order_age_ns", message_fields.compute_order_ages(session, ts_ns, market_count)
    del ts_ns
    yield "size_change", message_fields.compute_size_changes(session, market_count)

    sides = session.read_sides()
    yield "side", compute_side(sides)
    books_by_market = [MarketBook(session, code) for code in range(market_count)]
    yield "distance", compute_distance(session, sides, books_by_market)
    del sides
    for name in ["spread", "best_bid_size", "best_ask_size", "imbalance", "mid_move"]:
        yield name, compute_book_field(session, books_by_market, name)
