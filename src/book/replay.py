"""Replays the sessions of one market, event by event, with all the checks.

The book is kept from one session to the next: only the Monday file starts with a snapshot.
"""

from src.book import flow as event_flow
from src.book import messages
from src.book.checks import BookChecks
from src.book.order_book import OrderBook


class BookReplay:
    """One market. Give each session file, in time order, to `run_session`."""

    def __init__(self, depth, block_rows):
        self.book = OrderBook()
        self.depth = depth
        self.block_rows = block_rows
        self.reloaded_together = set()
        self.reloaded_same_size = set()

    def run_session(self, path, observers):
        """Replays one file and returns its BookChecks.

        observers: objects with `before_event(book, event)` and
        `after_event(book, event, flow)`. They read the book, they must not change it.
        """
        checks = BookChecks(self.reloaded_together, self.reloaded_same_size)
        depth_at_start = self._total_depth()
        volumes = [0, 0]
        for event in messages.read_events(path, self.block_rows):
            # The R of the weekly CME snapshot has no snapshot flag: look at the last message.
            if event[-1].is_snapshot:
                self._apply_snapshot(event, checks)
                depth_at_start = self._total_depth()
                volumes = [0, 0]
            else:
                flow = self._apply_market_event(event, checks, observers)
                volumes[0] += flow.bids.added - flow.bids.cancelled - flow.bids.executed
                volumes[1] += flow.asks.added - flow.asks.cancelled - flow.asks.executed
        depth_at_end = self._total_depth()
        for side_number in range(2):
            change = depth_at_end[side_number] - depth_at_start[side_number]
            if change != volumes[side_number]:
                checks.note("depth_errors", event[-1].event_index)
        if checks.open_period is not None:
            checks.crossed_periods.append(checks.open_period)
        return checks

    def _apply_market_event(self, event, checks, observers):
        """A real market event: checks, observers, then the book."""
        has_trade = False
        for message in event:
            if message.action == "T":
                has_trade = True
        if has_trade:
            checks.check_trades(self.book, event)
        for observer in observers:
            observer.before_event(self.book, event)
        flow = event_flow.apply_event(self.book, event, self.depth)
        checks.check_after_event(self.book, event, flow)
        for observer in observers:
            observer.after_event(self.book, event, flow)
        return flow

    def _apply_snapshot(self, event, checks):
        """A snapshot: our book is copied BEFORE the R of the snapshot empties it.

        Where the snapshot shows a reloaded iceberg at its old place, we keep our queue.
        """
        our_queues = self.book.export_queues()
        flow = event_flow.apply_event(self.book, event, self.depth)
        for event_index, text in flow.errors:
            checks.note("impossible_messages", event_index)
        if len(our_queues) > 0:
            old_place_levels = checks.check_snapshot(event[0].ts_ns, our_queues, self.book.export_queues())
            for side, price in old_place_levels:
                order_ids = []
                for order_id, size in our_queues[(side, price)]:
                    order_ids.append(order_id)
                self.book.reorder_queue(side, price, order_ids)

    def _total_depth(self):
        """Contracts in the whole book: (bids, asks)."""
        return self.book.bids.total_size(), self.book.asks.total_size()
