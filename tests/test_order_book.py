"""Tests of the L3 order book, on small hand-made examples."""

import random

import pytest

from src.book.order_book import BookError, OrderBook

PRICE = 86000


def make_queue():
    """One bid level with the queue A(5), B(2), C(3). Ids: 1, 2, 3."""
    book = OrderBook()
    book.add(1, "B", PRICE, 5)
    book.add(2, "B", PRICE, 2)
    book.add(3, "B", PRICE, 3)
    return book


def read_queue(book, side="B", price=PRICE):
    """Returns the queue of one level: [(order_id, size), ...]."""
    return book.export_queues()[(side, price)]


def test_first_in_first_out():
    """The queue keeps the order of arrival."""
    assert read_queue(make_queue()) == [(1, 5), (2, 2), (3, 3)]


def test_smaller_size_keeps_the_place():
    """B goes from 2 to 1 and stays second."""
    book = make_queue()
    book.modify(2, "B", PRICE, 1)
    assert read_queue(book) == [(1, 5), (2, 1), (3, 3)]
    assert book.bids.best_level() == (PRICE, 9)


def test_larger_size_goes_to_the_back():
    """A goes from 5 to 8 and loses the first place."""
    book = make_queue()
    book.modify(1, "B", PRICE, 8)
    assert read_queue(book) == [(2, 2), (3, 3), (1, 8)]
    assert book.bids.best_level() == (PRICE, 13)


def test_new_price_goes_to_the_back_of_the_new_level():
    """A moves one tick up, behind the order that already waits there."""
    book = make_queue()
    book.add(4, "B", PRICE + 1, 1)
    book.modify(1, "B", PRICE + 1, 5)
    assert read_queue(book, price=PRICE + 1) == [(4, 1), (1, 5)]
    assert read_queue(book) == [(2, 2), (3, 3)]


def test_cancel_removes_a_quantity():
    """C removes a part, then the rest. The level disappears with its last order."""
    book = OrderBook()
    book.add(1, "A", PRICE, 5)
    book.cancel(1, 2)
    assert read_queue(book, "A") == [(1, 3)]
    book.cancel(1, 3)
    assert book.export_queues() == {}
    assert book.asks.best_price() is None


def test_best_prices_and_levels():
    """The best bid is the highest, the best ask is the lowest."""
    book = OrderBook()
    book.add(1, "B", 100, 1)
    book.add(2, "B", 101, 2)
    book.add(3, "A", 104, 3)
    book.add(4, "A", 103, 4)
    book.add(5, "A", 103, 5)
    assert book.bids.top_levels(10) == [(101, 2, 1), (100, 1, 1)]
    assert book.asks.top_levels(1) == [(103, 9, 2)]
    assert book.asks.is_visible(103, 1)
    assert not book.asks.is_visible(104, 1)


def test_queue_position():
    """C has two orders and 7 contracts ahead."""
    assert make_queue().queue_position(3) == (2, 7)
    assert make_queue().queue_position(1) == (0, 0)


def test_impossible_messages_do_not_change_the_book():
    """Unknown order, negative size, order added twice: error, and the book stays the same."""
    book = make_queue()
    before = book.export_queues()
    with pytest.raises(BookError, match="Unknown"):
        book.cancel(99, 1)
    with pytest.raises(BookError, match="Unknown"):
        book.modify(99, "B", PRICE, 1)
    with pytest.raises(BookError, match="Negative"):
        book.cancel(2, 3)
    with pytest.raises(BookError, match="twice"):
        book.add(1, "B", PRICE, 1)
    with pytest.raises(BookError, match="side"):
        book.modify(1, "A", PRICE, 5)
    assert book.export_queues() == before


def test_random_messages_against_a_naive_book():
    """20,000 random messages: the fast levels are equal to a slow and simple count."""
    generator = random.Random(7)
    book = OrderBook()
    naive_orders = {}
    for number in range(20_000):
        choice = generator.random()
        if choice < 0.5 or len(naive_orders) == 0:
            side = generator.choice(["A", "B"])
            price = generator.randint(90, 110)
            size = generator.randint(1, 9)
            book.add(number, side, price, size)
            naive_orders[number] = [side, price, size]
        else:
            order_id = generator.choice(list(naive_orders)[:50])
            side, price, size = naive_orders[order_id]
            if choice < 0.85:
                book.cancel(order_id, size)
                del naive_orders[order_id]
            else:
                new_price = generator.randint(90, 110)
                new_size = generator.randint(1, 9)
                book.modify(order_id, side, new_price, new_size)
                naive_orders[order_id] = [side, new_price, new_size]
        if number % 200 == 0:
            assert book.bids.top_levels(5) == count_naive_levels(naive_orders, "B")[:5]
            assert book.asks.top_levels(5) == count_naive_levels(naive_orders, "A")[:5]


def count_naive_levels(orders, wanted_side):
    """Counts the levels from the plain list of orders, best price first."""
    levels = {}
    for side, price, size in orders.values():
        if side == wanted_side:
            total, count = levels.get(price, (0, 0))
            levels[price] = (total + size, count + 1)
    result = []
    for price in sorted(levels, reverse=(wanted_side == "B")):
        result.append((price, levels[price][0], levels[price][1]))
    return result
