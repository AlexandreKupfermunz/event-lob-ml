"""Same-day learning test: writes the report, from the measures saved by `run_same_day.py`.

Usage:
    uv run python scripts/report_same_day.py configs/continual/same_day.yaml
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.continual.same_day_measures import SameDayMeasures  # noqa: E402
from src.evaluation.same_day_report import build_report, list_missing_runs  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    measures = SameDayMeasures(PROJECT_ROOT / config["measures_dir"])
    missing = list_missing_runs(config, measures)
    if len(missing) > 0:
        print("{} runs are missing: run run_same_day.py first.".format(len(missing)))
        sys.exit(1)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, measures), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
