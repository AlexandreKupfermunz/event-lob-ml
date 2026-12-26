"""L3 limit order book of one market: every order, in its queue.

At each price the orders wait in a FIFO queue: first in, first out.
Only the actions A, C, M and R change the book (CLAUDE.md, section 3.4).

Queue rules of CME for a modified order:
- new price or larger size: the order goes to the back of the queue,
- smaller size: the order keeps its place.

A Python dict keeps the insertion order. So one dict per price level is a FIFO queue:
the first key is the front, and "delete then insert" sends an order to the back.
"""

import bisect

BID = "B"
ASK = "A"


class BookError(Exception):
    """A message that is impossible with the current book. The book is not changed."""


class Order:
    """One resting order."""

    __slots__ = ("order_id", "side", "price", "size")

    def __init__(self, order_id, side, price, size):
        self.order_id = order_id
        self.side = side
        self.price = price
        self.size = size


class PriceLevel:
    """All the orders at one price, from the front to the back of the queue."""

    __slots__ = ("queue", "total_size")

    def __init__(self):
        self.queue = {}          # order_id -> Order
        self.total_size = 0


class BookSide:
    """The bids or the asks.

    `ranks` is a sorted list where the best price is always the last item:
    rank = price for the bids, rank = -price for the asks.
    Most changes are near the best price, so near the end of the list: this is fast.
    """

    def __init__(self, side):
        self.side = side
        if side == BID:
            self.sign = 1
        else:
            self.sign = -1
        self.levels = {}         # price -> PriceLevel
        self.ranks = []

    def clear(self):
        """Removes every order."""
        self.levels = {}
        self.ranks = []

    def best_price(self):
        """Returns the best price, or None if this side is empty."""
        if len(self.ranks) == 0:
            return None
        return self.ranks[-1] * self.sign

    def best_level(self):
        """Returns (best price, total size), or None if this side is empty."""
        if len(self.ranks) == 0:
            return None
        price = self.ranks[-1] * self.sign
        return price, self.levels[price].total_size

    def is_visible(self, price, depth):
        """Tells if a price is among the `depth` best levels, or better than them."""
        if len(self.ranks) < depth:
            return True
        return price * self.sign >= self.ranks[-depth]

    def total_size(self):
        """Returns the number of contracts on this side. Slow: only for checks."""
        total = 0
        for level in self.levels.values():
            total += level.total_size
        return total

    def push_back(self, order):
        """Puts an order at the back of the queue of its price."""
        level = self.levels.get(order.price)
        if level is None:
            level = PriceLevel()
            self.levels[order.price] = level
            bisect.insort(self.ranks, order.price * self.sign)
        level.queue[order.order_id] = order
        level.total_size += order.size

    def remove(self, order):
        """Takes an order out of its queue. An empty price level disappears."""
        level = self.levels[order.price]
        del level.queue[order.order_id]
        level.total_size -= order.size
        if len(level.queue) == 0:
            del self.levels[order.price]
            position = bisect.bisect_left(self.ranks, order.price * self.sign)
            del self.ranks[position]

    def top_levels(self, depth):
        """Returns the best levels as a list of (price, total size, number of orders)."""
        result = []
        for rank in reversed(self.ranks[-depth:]):
            price = rank * self.sign
            level = self.levels[price]
            result.append((price, level.total_size, len(level.queue)))
        return result


class OrderBook:
    """The full book of one market."""

    def __init__(self):
        self.orders = {}         # order_id -> Order
        self.bids = BookSide(BID)
        self.asks = BookSide(ASK)

    def get_side(self, side):
        """Returns the bids or the asks."""
        if side == BID:
            return self.bids
        elif side == ASK:
            return self.asks
        else:
            raise BookError("An order needs a side, got " + str(side))

    def find_order(self, order_id):
        """Returns a resting order. Stops if it is unknown."""
        order = self.orders.get(order_id)
        if order is None:
            raise BookError("Unknown order " + str(order_id))
        return order

    def clear(self):
        """Action R: empties the book."""
        self.orders = {}
        self.bids.clear()
        self.asks.clear()

    def add(self, order_id, side, price, size):
        """Action A: a new order goes to the back of its queue."""
        if order_id in self.orders:
            raise BookError("Order added twice " + str(order_id))
        if size <= 0:
            raise BookError("Order without size " + str(order_id))
        book_side = self.get_side(side)
        order = Order(order_id, side, price, size)
        self.orders[order_id] = order
        book_side.push_back(order)

    def cancel(self, order_id, size):
        """Action C: removes a quantity. The order disappears when nothing is left."""
        order = self.find_order(order_id)
        if size > order.size:
            raise BookError("Negative size for order " + str(order_id))
        book_side = self.get_side(order.side)
        if size == order.size:
            book_side.remove(order)
            del self.orders[order_id]
        else:
            order.size -= size
            book_side.levels[order.price].total_size -= size

    def modify(self, order_id, side, price, size, size_before_change=None):
        """Action M: gives the new price and the new size of an order.

        size_before_change: the size to compare with. By default, the size in the book.
        It is smaller when a fill of the same event is not removed from the book yet.
        """
        order = self.find_order(order_id)
        if side != order.side:
            raise BookError("Order changes side " + str(order_id))
        if size <= 0:
            raise BookError("Order without size " + str(order_id))
        if size_before_change is None:
            size_before_change = order.size
        book_side = self.get_side(side)
        if price != order.price or size > size_before_change:
            book_side.remove(order)
            order.price = price
            order.size = size
            book_side.push_back(order)
        else:
            book_side.levels[price].total_size += size - order.size
            order.size = size

    def queue_position(self, order_id):
        """Returns (orders ahead, contracts ahead) for a resting order."""
        order = self.find_order(order_id)
        level = self.get_side(order.side).levels[order.price]
        orders_ahead = 0
        contracts_ahead = 0
        for other_id, other in level.queue.items():
            if other_id == order_id:
                break
            orders_ahead += 1
            contracts_ahead += other.size
        return orders_ahead, contracts_ahead

    def reorder_queue(self, side, price, order_ids):
        """Gives a new order to the queue of one price. The orders must be the same."""
        level = self.get_side(side).levels[price]
        if len(order_ids) != len(level.queue) or set(order_ids) != set(level.queue):
            raise BookError("Not the same orders at price " + str(price))
        new_queue = {}
        for order_id in order_ids:
            new_queue[order_id] = level.queue[order_id]
        level.queue = new_queue

    def export_queues(self):
        """Copies the book: {(side, price): [(order_id, size), ...]}, front of the queue first."""
        queues = {}
        for book_side in [self.bids, self.asks]:
            for price, level in book_side.levels.items():
                orders = []
                for order in level.queue.values():
                    orders.append((order.order_id, order.size))
                queues[(book_side.side, price)] = orders
        return queues
