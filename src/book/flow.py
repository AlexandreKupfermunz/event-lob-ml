"""Applies one CME event to the book, and measures what the event did.

Volumes of an event, for one side of the book, in contracts:
- added: new visible contracts (new orders, larger orders, iceberg reloads),
- cancelled: visible contracts removed without a trade,
- executed: visible contracts removed by a trade.
So, over the whole book: change of the depth = added - cancelled - executed.

A trade gives T, then F, then a C or an M. F does not change the book, but it tells us
that the next C or M of this order is an execution, not a cancel.
"""

from src.book.order_book import ASK, BID, BookError


class SideFlow:
    """Volumes of one event, on one side. `near` = inside the visible levels only."""

    __slots__ = ("added", "cancelled", "executed", "near_added", "near_cancelled", "near_executed")

    def __init__(self):
        self.added = 0
        self.cancelled = 0
        self.executed = 0
        self.near_added = 0
        self.near_cancelled = 0
        self.near_executed = 0


class EventFlow:
    """What one event did to the book."""

    __slots__ = ("bids", "asks", "errors")

    def __init__(self):
        self.bids = SideFlow()
        self.asks = SideFlow()
        self.errors = []         # (event_index, text) of the impossible messages

    def get_side(self, side):
        """Returns the volumes of the bids or of the asks."""
        if side == BID:
            return self.bids
        elif side == ASK:
            return self.asks
        else:
            raise BookError("An order needs a side, got " + str(side))


def record_added(side_flow, size, is_near):
    """Counts new visible contracts."""
    side_flow.added += size
    if is_near:
        side_flow.near_added += size


def record_removed(side_flow, removed, executed, is_near):
    """Counts contracts that left the book. `executed` is the part removed by a trade."""
    side_flow.executed += executed
    side_flow.cancelled += removed - executed
    if is_near:
        side_flow.near_executed += executed
        side_flow.near_cancelled += removed - executed


def apply_add(book, message, flow, depth):
    """Action A."""
    book.add(message.order_id, message.side, message.price, message.size)
    is_near = book.get_side(message.side).is_visible(message.price, depth)
    record_added(flow.get_side(message.side), message.size, is_near)


def apply_cancel(book, message, filled_size, flow, depth):
    """Action C. The part that was just filled is an execution, the rest is a real cancel."""
    order = book.find_order(message.order_id)
    is_near = book.get_side(order.side).is_visible(order.price, depth)
    book.cancel(message.order_id, message.size)
    executed = min(message.size, filled_size)
    record_removed(flow.get_side(order.side), message.size, executed, is_near)


def apply_modify(book, message, filled_size, flow, depth):
    """Action M.

    An iceberg shows only a part of its size. When this part is filled, CME shows a new part
    and sends the order to the back of the queue. The message is an M, sometimes with the same
    size as before. Example: 5 visible, 5 filled, M with size 5. Compared with the 5 of the
    book, nothing changes. Compared with the 0 left after the fill, the size goes up: back of
    the queue. So the size to compare with is the size after the fills of this event.
    """
    order = book.find_order(message.order_id)
    book_side = book.get_side(order.side)
    side_flow = flow.get_side(order.side)
    old_price = order.price
    old_size = order.size
    was_near = book_side.is_visible(old_price, depth)
    book.modify(message.order_id, message.side, message.price, message.size, old_size - filled_size)
    is_near = book_side.is_visible(message.price, depth)

    executed = min(old_size, filled_size)
    size_left = old_size - executed
    if message.price != old_price:
        record_removed(side_flow, old_size, executed, was_near)
        record_added(side_flow, message.size, is_near)
    elif message.size > size_left:
        record_removed(side_flow, executed, executed, was_near)
        record_added(side_flow, message.size - size_left, is_near)
    else:
        record_removed(side_flow, old_size - message.size, executed, was_near)


def apply_message(book, message, filled_sizes, flow, depth):
    """Applies one message. T, F and N do not change the book."""
    action = message.action
    if action == "A":
        apply_add(book, message, flow, depth)
    elif action == "C":
        filled_size = filled_sizes.pop(message.order_id, 0)
        apply_cancel(book, message, filled_size, flow, depth)
    elif action == "M":
        filled_size = filled_sizes.pop(message.order_id, 0)
        apply_modify(book, message, filled_size, flow, depth)
    elif action == "R":
        book.clear()
    elif action == "F":
        filled_sizes[message.order_id] = filled_sizes.get(message.order_id, 0) + message.size


def apply_event(book, event, depth):
    """Applies a whole event and returns its flow. An impossible message is skipped and listed."""
    flow = EventFlow()
    filled_sizes = {}
    for message in event:
        try:
            apply_message(book, message, filled_sizes, flow, depth)
        except BookError as error:
            flow.errors.append((message.event_index, str(error)))
    return flow


def order_flow_imbalance(bid_before, ask_before, bid_after, ask_after):
    """OFI of one event at the best prices (Cont, Kukanov, Stoikov 2014), in contracts.

    Each argument is (price, size) or None when the side is empty.
    Positive: buying pressure (bids grow or rise, asks shrink or rise).
    """
    if bid_before is None or ask_before is None or bid_after is None or ask_after is None:
        return 0
    imbalance = 0
    if bid_after[0] >= bid_before[0]:
        imbalance += bid_after[1]
    if bid_after[0] <= bid_before[0]:
        imbalance -= bid_before[1]
    if ask_after[0] <= ask_before[0]:
        imbalance -= ask_after[1]
    if ask_after[0] >= ask_before[0]:
        imbalance += ask_before[1]
    return imbalance
