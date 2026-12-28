"""Phase 9: report of every finished model on several weeks.

Usage:
    uv run python scripts/report_price.py configs/price/weeks_nq.yaml

It can be run before the transformers are finished. No PyTorch in this script.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.price_report import HorizonResults, build_report  # noqa: E402
from src.training.price_days import check_roles  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    check_roles(config)
    results = [HorizonResults(config, horizon, PROJECT_ROOT) for horizon in config["horizons"]]
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, results), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
