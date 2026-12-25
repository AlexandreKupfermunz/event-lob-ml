"""Price of the weeks to buy. Only free calls (`metadata`): nothing can be bought from here."""

import dataclasses
import datetime

from src.calendars.cme_sessions import CUT_TIME, NANOSECONDS_PER_SECOND, new_york_to_utc_ns
from src.calendars.contracts import find_week_contract
from src.eda.report_text import build_table, number_text
from src.ingestion.databento_download import estimate_request

SUNDAY = 6
AVAILABLE = "available"


@dataclasses.dataclass
class WeekEstimate:
    """Price of one week. The dictionaries have one value per market."""

    sunday: datetime.date
    role: str
    start: str
    end: str
    contracts: dict
    costs: dict
    messages: dict
    billable_gb: float
    sunday_cost: float         # part of the price before Monday 00:00 UTC
    problems: list             # days that Databento does not call "available"


def format_utc(moment):
    """Text for Databento."""
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_week_bounds(sunday):
    """Sunday 00:00 UTC to Friday 17:30 New York, as UTC texts. The daylight saving time is handled."""
    if sunday.weekday() != SUNDAY:
        raise ValueError("A week must start on a Sunday: " + sunday.isoformat())
    friday = sunday + datetime.timedelta(days=5)
    end_seconds = new_york_to_utc_ns(friday, CUT_TIME) // NANOSECONDS_PER_SECOND
    end = datetime.datetime.fromtimestamp(end_seconds, tz=datetime.timezone.utc)
    return sunday.isoformat() + "T00:00:00Z", format_utc(end)


def find_problems(client, dataset, sunday):
    """Days of the week with a known problem in the data, as texts."""
    friday = sunday + datetime.timedelta(days=5)
    conditions = client.metadata.get_dataset_condition(
        dataset=dataset, start_date=sunday.isoformat(), end_date=friday.isoformat())
    problems = []
    seen_days = set()
    for condition in conditions:
        seen_days.add(condition["date"])
        if condition["condition"] != AVAILABLE:
            problems.append(condition["date"] + " " + condition["condition"])
    for number in range(6):
        day = (sunday + datetime.timedelta(days=number)).isoformat()
        if day not in seen_days:
            problems.append(day + " no answer")
    return problems


def estimate_week(client, config, week_config):
    """Asks the price of one week, for the two markets."""
    sunday = datetime.date.fromisoformat(week_config["sunday"])
    start, end = build_week_bounds(sunday)
    monday_start = (sunday + datetime.timedelta(days=1)).isoformat() + "T00:00:00Z"
    contracts = {}
    costs = {}
    messages = {}
    billable_gb = 0.0
    sunday_cost = 0.0
    for market in config["markets"]:
        contract = find_week_contract(market, sunday)
        contracts[market] = contract
        costs[market] = 0.0
        for schema in config["schemas"]:
            estimate = estimate_request(client, config["dataset"], schema, [contract], config["stype_in"], start, end)
            costs[market] += estimate["cost_usd"]
            billable_gb += estimate["billable_gb"]
            if schema == "mbo":
                messages[market] = estimate["record_count"]
        sunday_cost += float(client.metadata.get_cost(
            dataset=config["dataset"], schema="mbo", symbols=[contract], stype_in=config["stype_in"],
            start=start, end=monday_start))
        if messages[market] == 0:
            raise ValueError("No message for " + contract + " in the week of " + week_config["sunday"])
    return WeekEstimate(sunday, week_config["role"], start, end, contracts, costs, messages, billable_gb,
                        sunday_cost, find_problems(client, config["dataset"], sunday))


def week_cost(estimate):
    """Price of a week, all markets."""
    return sum(estimate.costs.values())


def build_week_table(config, estimates):
    """One line per week, then the total."""
    markets = config["markets"]
    rows = []
    for estimate in estimates:
        row = [estimate.sunday.isoformat(), estimate.role]
        for market in markets:
            row += [estimate.contracts[market], "{:,}".format(estimate.messages[market]),
                    number_text(estimate.costs[market], 2)]
        problems = ", ".join(estimate.problems)
        if problems == "":
            problems = "none"
        rows.append(row + [number_text(week_cost(estimate), 2), number_text(estimate.sunday_cost, 2), problems])
    total = ["**Total**", ""]
    for market in markets:
        total += ["", "{:,}".format(sum(estimate.messages[market] for estimate in estimates)),
                  number_text(sum(estimate.costs[market] for estimate in estimates), 2)]
    rows.append(total + [number_text(sum(week_cost(estimate) for estimate in estimates), 2),
                         number_text(sum(estimate.sunday_cost for estimate in estimates), 2), ""])
    headers = ["Week (Sunday)", "Role"]
    for market in markets:
        headers += [market, "Messages", "$"]
    return build_table(headers + ["Week, $", "Of which Sunday, $", "Days with a problem"], rows)


def build_budget_table(config, estimates):
    """What is left to pay, with all the weeks, then without some training weeks."""
    credits = config["credits_left_usd"]
    kept = list(estimates)
    names = ["All the weeks"]
    totals = [sum(week_cost(estimate) for estimate in kept)]
    counts = [len(kept)]
    for removed in config["removal_order"]:
        kept = [estimate for estimate in kept if estimate.sunday.isoformat() != removed]
        names.append("Then without " + removed)
        totals.append(sum(week_cost(estimate) for estimate in kept))
        counts.append(len(kept))
    rows = []
    for name, total, count in zip(names, totals, counts):
        to_pay = max(0.0, total - credits)
        if to_pay <= config["personal_budget_usd"]:
            answer = "yes"
        else:
            answer = "**no**"
        rows.append([name, str(count), number_text(total, 2), number_text(to_pay, 2), answer])
    return build_table(["Choice", "Weeks", "Price, $", "To pay after the credits, $", "Inside the personal budget"],
                       rows)


def build_report(config, estimates, asked_at):
    """The whole report."""
    first_broken = config["broken_sunday_snapshots_since"]
    broken = [estimate.sunday.isoformat() for estimate in estimates if estimate.sunday.isoformat() >= first_broken]
    lines = [
        "# Price of the 13 weeks (plan B)", "",
        "Written by `scripts/estimate_weeks.py`, prices of Databento on " + asked_at + ". **Nothing is bought.**", "",
        "- Each week: Sunday 00:00 UTC to Friday 17:30 New York, `" + "` and `".join(config["schemas"]) + "`.",
        "- Billable size: {:,.1f} GB (not compressed).".format(sum(estimate.billable_gb for estimate in estimates)),
        "- Weeks with a broken Sunday snapshot (the book starts on Monday 00:00 UTC): " + ", ".join(broken) + ".",
        "- Rule of the journal: a week with a degraded day is replaced by the next one.", "",
        "## Weeks", "",
    ]
    lines += build_week_table(config, estimates)
    lines += ["## Budget", "", "Credits left: ${:.2f}. Personal budget: ${} at most. Taxes are not included."
              .format(config["credits_left_usd"], config["personal_budget_usd"]), ""]
    lines += build_budget_table(config, estimates)
    return "\n".join(lines).rstrip() + "\n"
