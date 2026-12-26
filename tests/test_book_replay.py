"""Tests of the replay: events, volumes, OFI, checks and output files."""

import pyarrow.parquet as pq

from src.book import flow, observers
from src.book.checks import BookChecks
from src.book.messages import Message, group_events
from src.book.order_book import OrderBook
from src.book.replay import BookReplay

DEPTH = 10


def make_event(messages, first_index=0, is_snapshot=False):
    """Builds one event from (action, side, price, size, order_id)."""
    event = []
    for number, (action, side, price, size, order_id) in enumerate(messages):
        is_last = number == len(messages) - 1
        index = first_index + number
        event.append(Message(index, index * 1000, action, side, price, size, order_id, is_last, is_snapshot))
    return event


def make_book():
    """Bids: 100 -> 1(5), 2(2). Asks: 101 -> 3(4)."""
    book = OrderBook()
    book.add(1, "B", 100, 5)
    book.add(2, "B", 100, 2)
    book.add(3, "A", 101, 4)
    return book


def apply_and_check(book, event, checks):
    """Same order as the real replay: trades, event, then the book after it."""
    checks.check_trades(book, event)
    result = flow.apply_event(book, event, DEPTH)
    checks.check_after_event(book, event, result)
    return result


def test_events_stop_at_the_last_flag():
    """Three messages, two events."""
    messages = make_event([("A", "B", 100, 1, 1), ("N", "N", None, 0, 0)]) + make_event([("A", "B", 99, 1, 2)], 2)
    assert [len(event) for event in group_events(messages)] == [2, 1]


def test_a_trade_is_executed_not_cancelled():
    """T and F do not change the book. The C after them is an execution."""
    book = make_book()
    checks = BookChecks(set())
    event = make_event([("T", "A", 100, 5, 9), ("F", "B", 100, 5, 1), ("C", "B", 100, 5, 1)])
    result = apply_and_check(book, event, checks)
    assert book.export_queues()[("B", 100)] == [(2, 2)]
    assert (result.bids.added, result.bids.cancelled, result.bids.executed) == (0, 0, 5)
    assert checks.problems(0, 10**18) == []


def test_iceberg_reload_goes_to_the_back():
    """Order 1 shows 5, is filled for 5, then shows 5 again: same size, but last in the queue."""
    book = make_book()
    event = make_event([("T", "A", 100, 5, 9), ("F", "B", 100, 5, 1), ("M", "B", 100, 5, 1)])
    result = apply_and_check(book, event, BookChecks(set()))
    assert book.export_queues()[("B", 100)] == [(2, 2), (1, 5)]
    assert (result.bids.added, result.bids.cancelled, result.bids.executed) == (5, 0, 5)


def test_partial_fill_keeps_the_place():
    """Order 1 is filled for 2 of 5: it stays first with 3."""
    book = make_book()
    event = make_event([("T", "A", 100, 2, 9), ("F", "B", 100, 2, 1), ("M", "B", 100, 3, 1)])
    result = apply_and_check(book, event, BookChecks(set()))
    assert book.export_queues()[("B", 100)] == [(1, 3), (2, 2)]
    assert (result.bids.added, result.bids.cancelled, result.bids.executed) == (0, 0, 2)


def test_fifo_error_is_found():
    """Order 2 is served before order 1, and nothing explains it."""
    checks = BookChecks(set())
    event = make_event([("T", "A", 100, 2, 9), ("F", "B", 100, 2, 2), ("C", "B", 100, 2, 2)])
    apply_and_check(make_book(), event, checks)
    assert checks.counts["queue_errors"] == 1


def test_self_match_prevention_is_not_an_error():
    """Order 1 is skipped, but CME cancels it in the same event."""
    checks = BookChecks(set())
    event = make_event([("T", "A", 100, 2, 9), ("F", "B", 100, 2, 2),
                        ("C", "B", 100, 2, 2), ("C", "B", 100, 5, 1)])
    result = apply_and_check(make_book(), event, checks)
    assert checks.counts["queue_errors"] == 0
    assert checks.counts["skipped_self_match"] == 1
    assert (result.bids.cancelled, result.bids.executed) == (5, 2)


def test_trade_better_than_the_best_price_is_found():
    """A buyer cannot pay 100 when the best ask is 101."""
    checks = BookChecks(set())
    apply_and_check(make_book(), make_event([("T", "B", 100, 1, 9)]), checks)
    assert checks.counts["trades_better_than_best"] == 1


def test_crossed_book_needs_an_auction():
    """A crossed book is explained only by a pause that ends with an auction."""
    cross = [("A", "B", 101, 1, 8)]
    auction = [("T", "N", 101, 1, 0), ("F", "B", 101, 1, 8), ("F", "A", 101, 1, 3),
               ("C", "B", 101, 1, 8), ("C", "A", 101, 1, 3)]
    cancel = [("C", "B", 101, 1, 8)]
    for ending, expected in [(auction, 0), (cancel, 1)]:
        book = make_book()
        checks = BookChecks(set())
        apply_and_check(book, make_event(cross), checks)
        apply_and_check(book, make_event(ending, 1), checks)
        assert len(checks.crossed_periods) == 1
        assert checks.count_unexplained_periods(0, 10**18) == expected


def test_order_flow_imbalance():
    """Bid grows by 3: +3. Bid moves up: + new size. Ask moves down: - new size."""
    ask = (101, 4)
    assert flow.order_flow_imbalance((100, 5), ask, (100, 8), ask) == 3
    assert flow.order_flow_imbalance((100, 5), ask, (100.5, 2), ask) == 2
    assert flow.order_flow_imbalance((100, 5), (102, 4), (100, 5), (101, 6)) == -6
    assert flow.order_flow_imbalance(None, ask, (100, 1), ask) == 0


def test_snapshot_is_compared_before_it_clears_the_book(monkeypatch):
    """The second snapshot has the right orders but a wrong queue order: 1 different level."""
    first = [("R", "N", None, 0, 0), ("A", "B", 100, 5, 1), ("A", "B", 100, 2, 2)]
    wrong = [("R", "N", None, 0, 0), ("A", "B", 100, 2, 2), ("A", "B", 100, 5, 1)]
    events = [make_event(first, 0, True), make_event(first, 3, True), make_event(wrong, 6, True)]
    monkeypatch.setattr("src.book.messages.read_events", lambda path, block_rows: iter(events))
    checks = BookReplay(DEPTH, 10).run_session("unused", [])
    assert [snapshot[3] for snapshot in checks.snapshots] == [0, 1]


def replay_with_snapshot(monkeypatch, last_snapshot, observers_list):
    """Order 1 (size 5) is filled and reloaded at size 5 before the last snapshot."""
    first = [("R", "N", None, 0, 0), ("A", "B", 100, 5, 1), ("A", "B", 100, 2, 2), ("A", "B", 100, 3, 3)]
    reload = [("T", "A", 100, 5, 9), ("F", "B", 100, 5, 1), ("M", "B", 100, 5, 1)]
    events = [make_event(first, 0, True), make_event(reload, 4), make_event(last_snapshot, 7, True)]
    monkeypatch.setattr("src.book.messages.read_events", lambda path, block_rows: iter(events))
    replay = BookReplay(DEPTH, 10)
    checks = replay.run_session("unused", observers_list)
    return replay, checks


def test_snapshot_with_the_old_place_of_a_reloaded_iceberg(monkeypatch):
    """The snapshot leaves order 1 at the front. It is counted apart, and our queue is kept."""
    snapshot = [("R", "N", None, 0, 0), ("A", "B", 100, 5, 1), ("A", "B", 100, 2, 2), ("A", "B", 100, 3, 3)]
    replay, checks = replay_with_snapshot(monkeypatch, snapshot, [])
    assert checks.snapshots[-1][3:] == (0, 1)
    assert checks.problems(0, 10**18) == []
    assert replay.book.export_queues()[("B", 100)] == [(2, 2), (3, 3), (1, 5)]


def test_a_reloaded_iceberg_does_not_hide_a_real_difference(monkeypatch):
    """Orders 2 and 3 are swapped, or a size is wrong: still a failed check."""
    swapped = [("R", "N", None, 0, 0), ("A", "B", 100, 5, 1), ("A", "B", 100, 3, 3), ("A", "B", 100, 2, 2)]
    wrong_size = [("R", "N", None, 0, 0), ("A", "B", 100, 4, 1), ("A", "B", 100, 2, 2), ("A", "B", 100, 3, 3)]
    for snapshot in [swapped, wrong_size]:
        replay, checks = replay_with_snapshot(monkeypatch, snapshot, [])
        assert checks.snapshots[-1][3:] == (1, 0)
        assert checks.problems(0, 10**18) == ["snapshot with 1 different levels"]


def test_output_files(tmp_path):
    """One state row per visible change. The queue place is read before the event."""
    book = make_book()
    state = observers.BookStateObserver(tmp_path / "state.parquet", 2, {})
    queue = observers.QueueObserver(tmp_path / "queue.parquet", {})
    events = [
        make_event([("A", "B", 100, 3, 4)], 0),
        make_event([("A", "B", 90, 1, 5)], 1),
        make_event([("A", "B", 80, 1, 6)], 2),       # third level: not visible with depth 2
        make_event([("C", "B", 100, 2, 2)], 3),
    ]
    for event in events:
        for observer in [state, queue]:
            observer.before_event(book, event)
        result = flow.apply_event(book, event, 2)
        for observer in [state, queue]:
            observer.after_event(book, event, result)
    state.finish()
    queue.finish()

    states = pq.read_table(tmp_path / "state.parquet").to_pydict()
    assert states["event_index"] == [0, 1, 3]
    assert states["ofi"] == [3, 0, -2]
    assert states["bid_size_0"] == [10, 10, 8]
    assert states["bid_count_0"] == [3, 3, 2]
    assert states["bid_price_1"] == [0, 90, 90]
    assert states["bid_cancelled"] == [0, 0, 2]
    places = pq.read_table(tmp_path / "queue.parquet").to_pydict()
    assert places["orders_ahead"] == [2, 0, 0, 1]
    assert places["contracts_ahead"] == [7, 0, 0, 5]
    assert places["distance_ticks"] == [0, 10, 20, 0]


def test_weekly_snapshot_is_not_a_market_event(monkeypatch):
    """The R of the Sunday snapshot has no snapshot flag. The observers must not see its orders."""
    event = make_event([("R", "N", None, 0, 0), ("A", "B", 100, 5, 1), ("A", "A", 101, 2, 2)], 0, True)
    event[0] = event[0]._replace(is_snapshot=False)
    monkeypatch.setattr("src.book.messages.read_events", lambda path, block_rows: iter([event]))

    class CountingObserver:
        """Counts the events that it receives."""

        def __init__(self):
            self.count = 0

        def before_event(self, book, event):
            """Counts one event."""
            self.count += 1

        def after_event(self, book, event, flow):
            """Nothing to do."""

    observer = CountingObserver()
    replay = BookReplay(DEPTH, 10)
    replay.run_session("unused", [observer])
    assert observer.count == 0
    assert replay.book.export_queues() == {("B", 100): [(1, 5)], ("A", 101): [(2, 2)]}
