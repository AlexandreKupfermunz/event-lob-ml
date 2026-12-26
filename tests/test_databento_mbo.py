"""Tests of the DBN -> Parquet conversion, on small hand-made messages."""

import datetime

import numpy as np
import pyarrow.parquet as pq
import pytest

from src.normalization import databento_mbo, mbo_schema, quality, quality_report

LIMITS = {"trade_jump_ticks": 40, "silence_seconds": 10}
NO_PRICE = mbo_schema.UNDEFINED_PRICE
LAST = mbo_schema.FLAG_LAST
SNAPSHOT = mbo_schema.FLAG_SNAPSHOT

RAW_DTYPE = np.dtype([
    ("instrument_id", "<u4"), ("ts_event", "<u8"), ("order_id", "<u8"), ("price", "<i8"),
    ("size", "<u4"), ("flags", "u1"), ("action", "S1"), ("side", "S1"),
    ("ts_recv", "<u8"), ("sequence", "<u4"),
])


def make_rows(messages, start="2025-02-03T15:00:00+00:00"):
    """Builds raw rows from (action, side, order_id, price in points, size, flags, sequence).

    Each message arrives 1 microsecond after the previous one.
    """
    start_ns = int(datetime.datetime.fromisoformat(start).timestamp()) * 1_000_000_000
    rows = np.zeros(len(messages), dtype=RAW_DTYPE)
    for number, message in enumerate(messages):
        action, side, order_id, price, size, flags, sequence = message
        if price is None:
            raw_price = NO_PRICE
        else:
            raw_price = int(price * mbo_schema.PRICE_UNITS_PER_POINT)
        ts_ns = start_ns + number * 1000
        rows[number] = (7, ts_ns, order_id, raw_price, size, flags, action, side, ts_ns, sequence)
    return rows


def run(blocks, output_dir):
    """Runs the conversion with the settings of NQ."""
    return databento_mbo.normalize_blocks(blocks, output_dir, 0.25, "CME", "NQH5", LIMITS)


def test_prices_become_whole_ticks():
    """21,500.25 points = 86,001 ticks. No price stays empty (null)."""
    rows = make_rows([(b"A", b"B", 1, 21500.25, 2, LAST, 1), (b"N", b"N", 0, None, 0, LAST, 2)])
    table = databento_mbo.convert_block(rows, 0, 0.25, "CME", "NQH5")
    assert table["price_ticks"].to_pylist() == [86001, None]


def test_price_off_tick_stops_the_program():
    """A price between two ticks is never rounded."""
    rows = make_rows([(b"A", b"B", 1, 21500.10, 2, LAST, 1)])
    with pytest.raises(ValueError, match="not on a tick"):
        databento_mbo.convert_block(rows, 0, 0.25, "CME", "NQH5")


def test_order_without_price_stops_the_program():
    """Only R and N may have no price."""
    rows = make_rows([(b"A", b"B", 1, None, 2, LAST, 1)])
    with pytest.raises(ValueError, match="no price"):
        databento_mbo.convert_block(rows, 0, 0.25, "CME", "NQH5")


def test_unknown_action_stops_the_program():
    """A new letter must never be ignored in silence."""
    rows = make_rows([(b"Z", b"B", 1, 100.0, 2, LAST, 1)])
    with pytest.raises(ValueError, match="Unknown letters"):
        databento_mbo.convert_block(rows, 0, 0.25, "CME", "NQH5")


def test_snapshot_is_marked_and_kept():
    """Snapshot messages stay in the table, with is_snapshot = True."""
    rows = make_rows([
        (b"R", b"N", 0, None, 0, SNAPSHOT, 0),
        (b"A", b"B", 1, 100.0, 2, SNAPSHOT | LAST, 5),
        (b"A", b"B", 2, 100.0, 2, LAST, 9),
    ])
    table = databento_mbo.convert_block(rows, 0, 0.25, "CME", "NQH5")
    assert table["is_snapshot"].to_pylist() == [True, True, False]
    assert table["is_last_in_event"].to_pylist() == [False, True, True]


def test_blocks_never_cut_an_event():
    """An event that starts in one block and ends in the next one stays whole."""
    rows = make_rows([
        (b"A", b"B", 1, 100.0, 1, LAST, 1),
        (b"T", b"A", 9, 100.0, 1, 0, 2),
        (b"F", b"B", 1, 100.0, 1, 0, 2),
        (b"C", b"B", 1, 100.0, 1, LAST, 2),
        (b"A", b"B", 2, 100.0, 1, LAST, 3),
    ])
    blocks = list(databento_mbo.align_blocks([rows[:3], rows[3:]]))
    assert [len(block) for block in blocks] == [1, 3, 1]
    assert np.array_equal(np.concatenate(blocks), rows)


def test_two_sessions_give_two_files(tmp_path):
    """event_index continues from one file to the next, and the order never changes."""
    message = (b"A", b"B", 1, 100.0, 1, LAST, 1)
    before = make_rows([message, message], start="2025-02-03T22:00:00+00:00")
    after = make_rows([message], start="2025-02-03T22:45:00+00:00")
    before["sequence"] = [1, 2]
    after["sequence"] = [3]
    run([np.concatenate([before, after])], tmp_path)

    first = pq.read_table(tmp_path / "2025-02-03.parquet")
    second = pq.read_table(tmp_path / "2025-02-04.parquet")
    assert first["event_index"].to_pylist() == [0, 1]
    assert second["event_index"].to_pylist() == [2]
    assert list(tmp_path.glob("*.partial")) == []


def test_result_does_not_depend_on_block_size(tmp_path):
    """Reading 1 row or 6 rows at a time gives the same table and the same counters."""
    rows = make_rows([
        (b"A", b"B", 1, 100.0, 3, LAST, 1),
        (b"T", b"A", 9, 100.0, 1, 0, 2),
        (b"F", b"B", 1, 100.0, 1, 0, 2),
        (b"C", b"B", 1, 100.0, 1, LAST, 2),
        (b"M", b"B", 1, 99.75, 2, LAST, 3),
        (b"M", b"B", 1, 99.75, 2, LAST, 3),
    ])
    rows["ts_event"][5] = rows["ts_event"][4]    # the last row is a true copy
    one_block = run([rows], tmp_path / "one")
    many_blocks = run([rows[number:number + 1] for number in range(len(rows))], tmp_path / "many")
    table_one = pq.read_table(tmp_path / "one" / "2025-02-03.parquet")
    table_many = pq.read_table(tmp_path / "many" / "2025-02-03.parquet")
    assert table_one.to_pylist() == table_many.to_pylist()
    assert one_block[0].counts == many_blocks[0].counts
    assert one_block[0].counts["duplicates"] == 1


def test_an_iceberg_reloaded_twice_is_not_a_copy():
    """Seen on 2025-07-09 at 10:00:00 (ES): the same M twice in one packet, with a fill between them."""
    reload = (b"M", b"B", 1, 100.0, 1, LAST, 2)
    fill = (b"F", b"B", 1, 100.0, 1, 0, 2)
    other_fill = (b"F", b"B", 7, 100.0, 1, 0, 2)
    for between, expected in [(fill, 0), (other_fill, 1)]:
        rows = make_rows([reload, (b"T", b"A", 9, 100.0, 1, 0, 2), between, reload])
        rows["ts_event"] = rows["ts_event"][0]
        assert quality.count_duplicates(rows) == expected


def test_fill_volume_is_explained():
    """Three trades of 2 contracts: normal, aggressor already in the book, auction."""
    rows = make_rows([
        (b"T", b"A", 9, 100.0, 2, 0, 1),
        (b"F", b"B", 1, 100.0, 2, LAST, 1),
        (b"T", b"A", 5, 100.0, 2, 0, 2),
        (b"F", b"B", 2, 100.0, 2, 0, 2),
        (b"F", b"A", 5, 100.0, 2, LAST, 2),
        (b"T", b"N", 0, 100.0, 2, 0, 3),
        (b"F", b"N", 3, 100.0, 2, 0, 3),
        (b"F", b"N", 4, 100.0, 2, LAST, 3),
    ])
    volumes = quality.explain_fills(rows)
    assert volumes == {"fill_passive": 4, "fill_resting_aggressor": 2, "fill_auction": 4}


def test_report_shows_a_problem(tmp_path):
    """A sequence that goes back is visible in the verdict."""
    rows = make_rows([(b"A", b"B", 1, 100.0, 1, LAST, 5), (b"A", b"B", 2, 100.0, 1, LAST, 4)])
    qualities = run([rows], tmp_path)
    report = quality_report.build_report("NQH5", qualities, LIMITS)
    assert "PROBLEM, sequence_goes_back: 1" in report
