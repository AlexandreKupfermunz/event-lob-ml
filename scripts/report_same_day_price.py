"""Same-day test on the price: writes the report.

Usage:
    uv run python scripts/report_same_day_price.py configs/continual/same_day_price.yaml

Run `run_same_day_price.py` first. No PyTorch in this script.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.same_day_price_report import build_report, list_missing_runs  # noqa: E402


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config = load_yaml(sys.argv[1])
    price_config = load_yaml(PROJECT_ROOT / config["price_config"])
    missing = list_missing_runs(config, price_config, PROJECT_ROOT)
    if len(missing) > 0:
        print("{} runs are missing: run run_same_day_price.py first.".format(len(missing)))
        sys.exit(1)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, price_config, PROJECT_ROOT), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
