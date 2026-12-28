"""Phase 9: logistic regression and LightGBM on several weeks.

Usage:
    uv run python scripts/run_price_reference.py configs/price/weeks_nq.yaml

Run it again to go on after a stop. No PyTorch in this script: on the Mac, it can block LightGBM.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.price_days import check_roles  # noqa: E402
from src.training.price_reference import run_references  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    check_roles(config)
    run_references(config, PROJECT_ROOT)


if __name__ == "__main__":
    main()
