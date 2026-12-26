"""Tests of the contracts and of the price of the weeks. No network."""

import datetime
import pathlib

import pytest
import yaml

from src.calendars.contracts import find_contract, find_expiry, find_week_contract
from src.calendars.weeks import build_week_bounds
from src.ingestion.week_estimate import build_report, estimate_week, list_weeks_to_buy, week_cost

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((PROJECT_ROOT / "configs/downloads/full_period_weeks.yaml").read_text(encoding="utf-8"))
CONFIG.update(yaml.safe_load((PROJECT_ROOT / "configs/weeks.yaml").read_text(encoding="utf-8")))
CONFIG.update({"credits_usd": 125, "personal_budget_usd": 100})       # fixed here: the real budget can change
CONFIG.update(yaml.safe_load((PROJECT_ROOT / "configs/known_data_problems.yaml").read_text(encoding="utf-8")))
WEEKS = CONFIG["weeks"][1:]           # without the prototype week


class FakeMetadata:
    """$2 per message schema and per day asked. One degraded day. Any other call would fail."""

    def __init__(self):
        self.requests = []

    def get_cost(self, dataset, schema, symbols, stype_in, start, end):
        self.requests.append((schema, symbols[0], start, end))
        if schema == "definition":
            return 0.01
        days = (datetime.date.fromisoformat(end[:10]) - datetime.date.fromisoformat(start[:10])).days
        return 2.0 * days

    def get_billable_size(self, **request):
        return 1_000_000_000

    def get_record_count(self, **request):
        return 1000

    def get_dataset_condition(self, dataset, start_date, end_date):
        first = datetime.date.fromisoformat(start_date)
        days = [(first + datetime.timedelta(days=number)).isoformat() for number in range(6)]
        return [{"date": day, "condition": "degraded" if day == "2025-05-13" else "available"} for day in days]


class FakeClient:
    """Has no batch and no timeseries: a purchase is impossible."""

    def __init__(self):
        self.metadata = FakeMetadata()


def test_contracts():
    """Known expiries, and the change on the Monday before."""
    assert find_expiry(2025, 3) == datetime.date(2025, 3, 21)
    assert find_expiry(2026, 9) == datetime.date(2026, 9, 18)
    assert find_contract("NQ", datetime.date(2025, 2, 3)) == "NQH5"
    assert find_contract("ES", datetime.date(2025, 3, 16)) == "ESH5"
    assert find_contract("ES", datetime.date(2025, 3, 17)) == "ESM5"
    assert find_contract("NQ", datetime.date(2025, 12, 31)) == "NQH6"


def test_contracts_of_the_weeks():
    """The list worked out by hand."""
    found = [find_week_contract("NQ", datetime.date.fromisoformat(week["sunday"])) for week in WEEKS]
    assert found == ["NQM5", "NQM5", "NQU5", "NQU5", "NQZ5", "NQZ5", "NQH6", "NQH6", "NQM6", "NQM6", "NQU6", "NQZ6",
                     "NQZ6"]


def test_the_weeks_follow_the_plan():
    """One week every 7 weeks, moved by one week at most (holidays). 8 + 2 + 3 weeks."""
    first = datetime.date(2025, 2, 2)
    for number, week in enumerate(WEEKS):
        planned = first + datetime.timedelta(weeks=7 * (number + 1))
        assert (datetime.date.fromisoformat(week["sunday"]) - planned).days in [0, 7]
    roles = [week["role"] for week in WEEKS]
    assert [roles.count(role) for role in ["training", "validation", "final test"]] == [8, 2, 3]


def test_week_bounds():
    """17:30 New York is 21:30 UTC in summer and 22:30 UTC in winter."""
    assert build_week_bounds(datetime.date(2025, 7, 6)) == ("2025-07-06T00:00:00Z", "2025-07-11T21:30:00Z")
    assert build_week_bounds(datetime.date(2026, 11, 1)) == ("2026-11-01T00:00:00Z", "2026-11-06T22:30:00Z")
    with pytest.raises(ValueError):
        build_week_bounds(datetime.date(2025, 7, 7))


def test_estimate_and_report():
    """Sums of the two markets, Sunday apart, degraded day shown, budget with the removal order."""
    client = FakeClient()
    estimates = [estimate_week(client, CONFIG, week) for week in WEEKS]
    assert week_cost(estimates[0]) == pytest.approx(2 * (2.0 * 5 + 0.01))
    assert estimates[0].sunday_cost == pytest.approx(4.0)
    assert estimates[1].problems == ["2025-05-13 degraded"]
    assert estimates[2].problems == []
    assert ("mbo", "NQM5", "2025-03-23T00:00:00Z", "2025-03-28T21:30:00Z") in client.metadata.requests
    report = build_report(CONFIG, estimates, "today", 13.26)
    assert "2025-05-13 degraded" in report
    assert "| All the weeks | 13 | 260.26 | 148.52 | **no** |" in report
    assert "| Then without 2026-01-11 | 10 | 200.20 | 88.46 | yes |" in report


def test_a_week_on_the_disk_is_not_to_buy(tmp_path):
    """Both markets are needed."""
    folder = tmp_path / "databento" / CONFIG["dataset"] / "mbo"
    for contract in ["NQH5", "ESH5", "NQM5"]:
        (folder / contract).mkdir(parents=True)
    (folder / "NQH5" / "20250202T0000_20250207T2200.dbn.zst").touch()
    (folder / "ESH5" / "20250202T0000_20250207T2200.dbn.zst").touch()
    (folder / "NQM5" / "20250323T0000_20250328T2130.dbn.zst").touch()
    assert list_weeks_to_buy(CONFIG, tmp_path) == WEEKS
