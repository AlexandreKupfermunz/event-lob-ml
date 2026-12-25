"""Tests of the broken Sundays: where the file is cut, and what the later steps do without these hours."""

import numpy as np
import pyarrow.parquet as pq
import pytest

from src.labels.volatility import fit_profile
from src.normalization import databento_mbo, quality_report
from src.normalization.week_start import find_first_row, skip_rows
from tests.test_databento_mbo import LAST, LIMITS, SNAPSHOT, make_rows, run

BROKEN_SINCE = "2025-12-07"


def make_week(sunday, monday, sunday_flags):
    """A snapshot and one order on Sunday, then the snapshot of Monday 00:00 UTC and one order."""
    evening = make_rows([
        (b"R", b"N", 0, None, 0, 0, 0),
        (b"A", b"B", 1, 100.0, 1, sunday_flags | LAST, 5),
        (b"A", b"B", 2, 100.0, 1, LAST, 6),
    ], start=sunday + "T23:30:00+00:00")
    night = make_rows([
        (b"R", b"N", 0, None, 0, SNAPSHOT, 0),
        (b"A", b"B", 2, 100.0, 1, SNAPSHOT, 6),
        (b"A", b"B", 1, 100.0, 1, SNAPSHOT | LAST, 5),
        (b"A", b"A", 3, 101.0, 1, LAST, 7),
    ], start=monday + "T00:00:00+00:00")
    return np.concatenate([evening, night])


@pytest.mark.parametrize("block_size", [1, 2, 3, 4, 7])
def test_broken_sunday_is_cut_at_the_monday_snapshot(block_size):
    """For any size of the blocks."""
    rows = make_week("2026-01-11", "2026-01-12", 0)
    blocks = [rows[first:first + block_size] for first in range(0, len(rows), block_size)]
    first_row = find_first_row(blocks, BROKEN_SINCE)
    assert first_row == 3
    assert np.array_equal(np.concatenate(list(skip_rows(blocks, first_row))), rows[3:])


def test_good_sunday_is_kept():
    """Before the date of the problem, nothing is skipped."""
    rows = make_week("2025-11-30", "2025-12-01", SNAPSHOT)
    assert find_first_row([rows], BROKEN_SINCE) == 0
    assert np.array_equal(np.concatenate(list(skip_rows([rows], 0))), rows)


def test_unknown_problem_stops_the_program():
    """No flag on Sunday before the date of the problem, no snapshot on Monday, or an event cut in two."""
    with pytest.raises(ValueError, match="does not start with a snapshot"):
        find_first_row([make_week("2025-11-30", "2025-12-01", 0)], BROKEN_SINCE)
    rows = make_week("2026-01-11", "2026-01-12", 0)
    without_snapshot = np.concatenate([rows[:3], rows[6:]])
    with pytest.raises(ValueError, match="not the start of a snapshot"):
        find_first_row([without_snapshot], BROKEN_SINCE)
    cut_event = rows.copy()
    cut_event["flags"][2] = 0
    with pytest.raises(ValueError, match="cut in two"):
        find_first_row([cut_event], BROKEN_SINCE)
    with pytest.raises(ValueError, match="stops before Monday"):
        find_first_row([rows[:3]], BROKEN_SINCE)


def test_the_rows_keep_their_place_in_the_raw_file(tmp_path):
    """event_index is still the row number of the raw file, and the report says what is ignored."""
    rows = make_week("2026-01-11", "2026-01-12", 0)
    qualities = databento_mbo.normalize_blocks(skip_rows([rows], 3), tmp_path, 0.25, "CME", "NQH6", LIMITS, 3)
    table = pq.read_table(tmp_path / "2026-01-12.parquet")
    assert table["event_index"].to_pylist() == [3, 4, 5, 6]
    assert table["is_snapshot"].to_pylist() == [True, True, True, False]
    assert "3 messages before Monday 00:00 UTC are ignored" in quality_report.build_report("NQH6", qualities, LIMITS, 3)
    run([rows], tmp_path / "all")
    assert "are ignored" not in quality_report.build_report("NQH6", qualities, LIMITS)


def test_shape_of_the_day_with_missing_hours():
    """The first part of the day comes from the complete session. The other parts are not deformed."""
    complete = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    cut = 100 * complete
    cut[:2] = np.nan
    expected = fit_profile([complete, complete], 10, 20)
    assert np.allclose(fit_profile([complete, cut], 10, 20).shape, expected.shape)
    with pytest.raises(ValueError, match="no data"):
        fit_profile([cut, cut], 10, 20)
