"""One week, from its raw files to its tokens and its features: normalization, books, merge, tokens, features.

Usage:
    uv run python scripts/run_week.py 2026-01-11
    uv run python scripts/run_week.py 2025-02-02 --output-root data/check

Run the same command again to go on after a stop: the complete stages are not done again.
--output-root  writes everything in another folder, to compare it with the files that exist.
--overwrite    builds again files that were written by another script.
--no-tokens    for a new week, before the last version of the vocabulary: the tokens would be written twice.
It uses no network and costs nothing.
"""

import argparse
import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.macro_calendar import UncheckedWeek  # noqa: E402
from src.calendars.weeks import find_week  # noqa: E402
from src.pipeline.week_run import FailedCheck, WeekRun  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_arguments():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sunday", help="the Sunday of the week, for example 2026-01-11")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-tokens", action="store_true")
    return parser.parse_args()


def move_outputs(config, output_root):
    """The same config, with every output in another folder."""
    moved = dict(config)
    moved["interim_dir"] = output_root + "/interim"
    moved["tokens_dir"] = output_root + "/tokens"
    moved["reports_dir"] = output_root + "/reports"
    return moved


def main():
    """Script entry point."""
    arguments = read_arguments()
    config = load_yaml(PROJECT_ROOT / "configs" / "pipeline.yaml")
    if arguments.output_root is not None:
        config = move_outputs(config, arguments.output_root)
    week = find_week(load_yaml(PROJECT_ROOT / "configs" / "weeks.yaml"), arguments.sunday)
    print("Week of", week.name, "(" + week.role + "):", ", ".join(week.contracts.values()), flush=True)
    start_time = time.time()
    try:
        WeekRun(config, week, PROJECT_ROOT, arguments.overwrite, with_tokens=not arguments.no_tokens).run()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on.")
        sys.exit(1)
    except (FailedCheck, FileExistsError, FileNotFoundError, UncheckedWeek) as error:
        print("Stopped:", error)
        sys.exit(1)
    print("Week complete in {:.1f} minutes".format((time.time() - start_time) / 60))


if __name__ == "__main__":
    main()
