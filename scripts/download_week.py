"""Buys and downloads one week of the plan: NQ and ES, `definition` and `mbo`.

Usage:
    uv run python scripts/download_week.py 2026-01-11
    uv run python scripts/download_week.py 2026-01-11 --use-personal-budget

1. Free: exact price, days with a problem, money already spent. Then it waits for "yes".
2. Paid: one job per file. After a stop, the same command goes on and does not pay again.
The total never goes above the credits. With --use-personal-budget, it can use the personal budget too.
A week of the final test is refused.
"""

import argparse
import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.weeks import FINAL_TEST, find_week  # noqa: E402
from src.ingestion.databento_client import create_client  # noqa: E402
from src.ingestion.spending import check_budget, find_spending  # noqa: E402
from src.ingestion.week_download import WeekDownload  # noqa: E402
from src.ingestion.week_estimate import find_problems  # noqa: E402

RAW_ROOT = PROJECT_ROOT / "data" / "raw"


def load_yaml(name):
    """Reads a YAML file of configs/."""
    with open(PROJECT_ROOT / "configs" / name, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_arguments():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sunday", help="the Sunday of the week, for example 2026-01-11")
    parser.add_argument("--use-personal-budget", action="store_true")
    return parser.parse_args()


def print_money(budget, spent_usd, price_usd):
    """What is spent, and what is left after this week."""
    print("Already spent:       ${:.2f}".format(spent_usd))
    print("This week:           ${:.2f}".format(price_usd))
    left = budget["credits_usd"] - spent_usd - price_usd
    if left >= 0:
        print("Credits left after:  ${:.2f}".format(left))
    else:
        print("From your own money: ${:.2f} in total, taxes not included".format(-left))


def user_confirms():
    """Only "yes" starts the purchase."""
    return input("Buy this week? Type yes to confirm: ").strip().lower() == "yes"


def run(week, use_personal_budget, client):
    """The whole purchase of one week."""
    config = load_yaml("downloads/full_period_weeks.yaml")
    budget = load_yaml("budget.yaml")
    spent_usd, jobs = find_spending(client, RAW_ROOT)
    download = WeekDownload(client, config, week, RAW_ROOT, jobs)
    print("\n" + "\n".join(download.describe()) + "\n")
    if download.is_complete():
        print("This week is already here. Nothing to buy.")
        return
    price_usd = download.price()
    if price_usd > 0:
        problems = find_problems(client, config["dataset"], week.sunday)
        print("Days with a problem: " + (", ".join(problems) or "none"))
        print_money(budget, spent_usd, price_usd)
        check_budget(budget, spent_usd, price_usd, use_personal_budget)
        if not user_confirms():
            print("Cancelled. Nothing was bought.")
            return
    else:
        print("Everything is already paid: the download goes on.")
    download.download()
    print("\nWeek complete. Next: uv run python scripts/run_week.py", week.name)


def main():
    """Script entry point."""
    arguments = read_arguments()
    week = find_week(load_yaml("weeks.yaml"), arguments.sunday)
    print("Week of", week.name, "(" + week.role + "):", ", ".join(week.contracts.values()))
    if week.role == FINAL_TEST:
        print("Refused: this week is in the final test. It is not bought before phase 11.")
        sys.exit(1)
    try:
        run(week, arguments.use_personal_budget, create_client(PROJECT_ROOT))
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again: what is paid is not paid again.")
        sys.exit(1)
    except (ValueError, RuntimeError) as error:
        print("Stopped:", error)
        sys.exit(1)
    except OSError as error:
        print("Stopped, probably by the network:", error)
        print("Run the same command again: what is paid is not paid again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
