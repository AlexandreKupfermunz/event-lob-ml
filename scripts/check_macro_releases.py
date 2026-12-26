"""Checks the macro calendar of one week with its messages: the activity must jump at each release.

Usage:
    uv run python scripts/check_macro_releases.py 2026-01-11

Run `run_week.py` first. A week of the final test is refused. It uses no network and costs nothing.
Report: reports/weeks/<Sunday>/macro_releases.md
"""

import datetime
import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.cme_sessions import NEW_YORK, new_york_to_utc_ns  # noqa: E402
from src.calendars.macro_calendar import load_calendar  # noqa: E402
from src.calendars.release_activity import measure_activity, read_message_times  # noqa: E402
from src.calendars.release_report import build_report  # noqa: E402
from src.calendars.weeks import FINAL_TEST, find_week  # noqa: E402
from src.pipeline.week_paths import MBO, WeekPaths  # noqa: E402

CALENDAR_PATH = PROJECT_ROOT / "configs" / "calendars" / "macro_releases.yaml"


def load_yaml(name):
    """Reads a YAML file of configs/."""
    with open(PROJECT_ROOT / "configs" / name, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def measure_release(paths, release):
    """{(market, session): activity}, at the New York time of the release, on the 5 days of the week.

    The other days are only a comparison.
    """
    time_of_day = datetime.datetime.fromtimestamp(release.time_ns // 10**9, tz=NEW_YORK).time()
    activities = {}
    for market, contract in paths.week.contracts.items():
        for path in paths.session_files(paths.market_folder(contract, MBO)):
            day = datetime.date.fromisoformat(path.stem)
            activities[(market, path.stem)] = measure_activity(
                read_message_times(path), new_york_to_utc_ns(day, time_of_day))
    return activities


def main():
    """Script entry point."""
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    week = find_week(load_yaml("weeks.yaml"), sys.argv[1])
    if week.role == FINAL_TEST:
        print("Refused: this week is in the final test. It is not opened before phase 11.")
        sys.exit(1)
    releases = load_calendar(CALENDAR_PATH).major_releases(week.sunday)
    paths = WeekPaths(PROJECT_ROOT, load_yaml("pipeline.yaml"), week)
    try:
        measures = [(release, measure_release(paths, release)) for release in releases]
    except FileNotFoundError as error:
        print("This week is not built yet, run run_week.py first. Missing:", error)
        sys.exit(1)
    text, problems = build_report(week, measures)
    report_path = paths.report("macro_releases")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    print(text)
    print("Report:", report_path)
    if len(problems) > 0:
        print("Stopped:", "; ".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main()
