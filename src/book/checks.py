"""Checks of the rebuilt book. They count and describe problems, they never repair the book."""

import collections

from src.book.order_book import BID

MAX_EXAMPLES = 20


def is_book_crossed(book):
    """Tells if the best bid is at or above the best ask."""
    best_bid = book.bids.best_price()
    best_ask = book.asks.best_price()
    if best_bid is None or best_ask is None:
        return False
    return best_bid >= best_ask


def is_better_than_best(book, trade):
    """Tells if a trade has a better price for the aggressor than the best price of the book.

    This is impossible: a buyer pays at least the best ask, a seller gets at most the best bid.
    """
    if trade.side == BID:
        best_ask = book.asks.best_price()
        return best_ask is None or trade.price < best_ask
    else:
        best_bid = book.bids.best_price()
        return best_bid is None or trade.price > best_bid


def collect_passive_fills(event):
    """Groups the fills of the resting orders. Returns {order_id: (side, price, filled size)}.

    Not included: auctions (no FIFO rule to test on one side only) and the fill of an
    aggressor that was already in the book.
    """
    fills = {}
    trade = None
    for message in event:
        if message.action == "T":
            trade = message
        elif message.action == "F" and trade.side != "N" and message.order_id != trade.order_id:
            previous = fills.get(message.order_id)
            if previous is None:
                size = message.size
            else:
                size = previous[2] + message.size
            fills[message.order_id] = (message.side, message.price, size)
    return fills


def find_moved_orders(book, event, fills):
    """Finds the filled orders that arrived at their price during this same event.

    Example: a buyer takes all the asks at a price, the rest of its order waits there, and
    a seller hits it at once. The book before the event cannot know this order.
    """
    arrived = set()
    for message in event:
        if message.action == "A" or message.action == "T":
            arrived.add(message.order_id)
    moved = set()
    for order_id, (side, price, size) in fills.items():
        order = book.orders.get(order_id)
        if order_id in arrived and (order is None or order.price != price):
            moved.add(order_id)
    return moved


def is_only_reload_order(our_queue, snapshot_queue, reloaded_same_size):
    """Tells if two different queues differ only by the place of icebergs reloaded at the same size.

    The orders and the sizes must be the same. Without these icebergs, the two queues must be
    equal. Any other difference is a real problem.
    """
    if our_queue is None or snapshot_queue is None:
        return False
    if sorted(our_queue) != sorted(snapshot_queue):
        return False
    our_others = []
    for order_id, size in our_queue:
        if order_id not in reloaded_same_size:
            our_others.append(order_id)
    snapshot_others = []
    for order_id, size in snapshot_queue:
        if order_id not in reloaded_same_size:
            snapshot_others.append(order_id)
    return our_others == snapshot_others


class CrossedPeriod:
    """A stretch of time with a crossed book."""

    def __init__(self, start_ns):
        self.start_ns = start_ns
        self.end_ns = None
        self.event_count = 0
        # Trades with an aggressor, after the event that crossed the book.
        # None is expected while matching is paused.
        self.normal_trades = 0
        self.ended_by_auction = False


class BookChecks:
    """Counters of one session.

    reloaded_together: ids of the icebergs that were reloaded in the same event as another
    one, at the same price. Their order in the queue is not known.
    reloaded_same_size: ids of the icebergs whose reload did not show a larger size. CME sends
    them to the back of the queue (the fills prove it), but the daily snapshot of Databento
    leaves them at their old place.
    The two sets are shared between the sessions of one market.
    """

    def __init__(self, reloaded_together, reloaded_same_size=None):
        self.reloaded_together = reloaded_together
        if reloaded_same_size is None:
            self.reloaded_same_size = set()
        else:
            self.reloaded_same_size = reloaded_same_size
        self.counts = collections.Counter()
        self.examples = collections.defaultdict(list)
        self.crossed_periods = []
        self.open_period = None
        # (ts_ns, orders, levels, different levels, levels with an old place of an iceberg)
        self.snapshots = []

    def note(self, name, event_index):
        """Counts a case and keeps the first examples."""
        self.counts[name] += 1
        if len(self.examples[name]) < MAX_EXAMPLES:
            self.examples[name].append(event_index)

    def check_trades(self, book, event):
        """Runs before the event is applied: compares its trades with the waiting orders."""
        fills = collect_passive_fills(event)
        moved_orders = find_moved_orders(book, event, fills)
        hits_moved_order = len(moved_orders) > 0

        for message in event:
            if message.action == "T" and message.side != "N":
                self.counts["trades"] += 1
                if is_better_than_best(book, message):
                    if hits_moved_order:
                        self.note("trades_with_moved_order", message.event_index)
                    else:
                        self.note("trades_better_than_best", message.event_index)
        self._check_queues(book, event, fills, moved_orders)
        self._remember_reloads(book, event, fills)

    def _remember_reloads(self, book, event, fills):
        """Finds the icebergs reloaded together: the feed does not give their new order."""
        reloads = collections.defaultdict(list)
        for message in event:
            if message.action == "M" and message.order_id in fills:
                order = book.orders.get(message.order_id)
                if order is not None and order.price == message.price:
                    size_left = order.size - fills[message.order_id][2]
                    if message.size > size_left:
                        reloads[message.price].append(message.order_id)
                        if message.size <= order.size:
                            self.reloaded_same_size.add(message.order_id)
        for order_ids in reloads.values():
            if len(order_ids) > 1:
                self.counts["double_reloads"] += 1
                self.reloaded_together.update(order_ids)

    def _check_queues(self, book, event, fills, moved_orders):
        """Tests the FIFO rule: nobody is served before the orders ahead of him."""
        cancelled = set()
        for message in event:
            if message.action == "C":
                cancelled.add(message.order_id)

        touched_levels = set()
        for order_id, (side, price, size) in fills.items():
            self.counts["filled_orders"] += 1
            order = book.orders.get(order_id)
            if order_id in moved_orders:
                self.counts["fills_of_moved_orders"] += 1
            elif order is None or order.price != price or order.side != side:
                self.note("impossible_fills", event[0].event_index)
            else:
                touched_levels.add((side, price))
                if size > order.size:
                    self.counts["fills_larger_than_visible"] += 1
        for side, price in touched_levels:
            level = book.get_side(side).levels[price]
            self._check_one_queue(level, fills, cancelled, event[0].event_index)

    def _check_one_queue(self, level, fills, cancelled, event_index):
        """Walks one queue from the front to the last filled order.

        Each order on the way must be fully filled. One exception: an order cancelled by
        CME in the same event (self-match prevention: buyer and seller are the same firm).
        """
        fills_left = 0
        is_order_unknown = False
        for order_id in level.queue:
            if order_id in fills:
                fills_left += 1
            if order_id in self.reloaded_together:
                is_order_unknown = True
        for order_id, order in level.queue.items():
            filled_size = 0
            if order_id in fills:
                filled_size = fills[order_id][2]
                fills_left -= 1
            if fills_left == 0:
                break
            self.counts["queue_tests"] += 1
            if filled_size < order.size:
                if order_id in cancelled:
                    self.counts["skipped_self_match"] += 1
                elif is_order_unknown:
                    self.note("queue_errors_after_double_reload", event_index)
                else:
                    self.note("queue_errors", event_index)

    def check_after_event(self, book, event, flow):
        """Runs after the event: impossible messages and crossed book."""
        self.counts["events"] += 1
        for event_index, text in flow.errors:
            self.note("impossible_messages", event_index)
        last_message = event[-1]
        if is_book_crossed(book):
            if self.open_period is None:
                self.open_period = CrossedPeriod(last_message.ts_ns)
            else:
                self._count_normal_trades(event)
            self.open_period.event_count += 1
        elif self.open_period is not None:
            self._close_period(event)

    def _count_normal_trades(self, event):
        """Counts the trades with an aggressor while the book stays crossed."""
        for message in event:
            if message.action == "T" and message.side != "N":
                self.open_period.normal_trades += 1

    def _close_period(self, event):
        """The book is not crossed any more. An auction is the normal reason."""
        self.open_period.end_ns = event[-1].ts_ns
        for message in event:
            if message.action == "T" and message.side == "N":
                self.open_period.ended_by_auction = True
        self.crossed_periods.append(self.open_period)
        self.open_period = None

    def check_snapshot(self, ts_ns, our_queues, snapshot_queues):
        """Compares our book with a daily snapshot: every level, every order, in queue order.

        Returns the levels (side, price) where only the snapshot is wrong: it left a reloaded
        iceberg at its old place. They are counted apart and they are not a failed check.
        """
        prices = set(our_queues) | set(snapshot_queues)
        different_levels = 0
        old_place_levels = []
        order_count = 0
        for key in prices:
            order_count += len(snapshot_queues.get(key, []))
            our_queue = our_queues.get(key)
            snapshot_queue = snapshot_queues.get(key)
            if our_queue != snapshot_queue:
                if is_only_reload_order(our_queue, snapshot_queue, self.reloaded_same_size):
                    old_place_levels.append(key)
                else:
                    different_levels += 1
        self.snapshots.append((ts_ns, order_count, len(prices), different_levels, len(old_place_levels)))
        return old_place_levels

    def problems(self, open_ns, close_ns):
        """Lists the failed checks. An empty list means that the session is clean."""
        failed = []
        for name in ["impossible_messages", "trades_better_than_best", "impossible_fills",
                     "queue_errors", "depth_errors"]:
            if self.counts[name] > 0:
                failed.append(name + ": " + str(self.counts[name]))
        for snapshot in self.snapshots:
            if snapshot[3] > 0:
                failed.append("snapshot with " + str(snapshot[3]) + " different levels")
        if self.count_unexplained_periods(open_ns, close_ns) > 0:
            failed.append("crossed periods: " + str(self.count_unexplained_periods(open_ns, close_ns)))
        return failed

    def count_unexplained_periods(self, open_ns, close_ns):
        """Counts the crossed periods that are not a pause.

        A pause has no trade with an aggressor, and an auction ends it.
        Before the open and after the close, a crossed book is normal: nothing is matched.
        """
        count = 0
        for period in self.crossed_periods:
            is_market_closed = period.start_ns < open_ns or period.start_ns >= close_ns
            is_pause = period.normal_trades == 0 and period.ended_by_auction
            if not is_pause and not is_market_closed:
                count += 1
        return count
