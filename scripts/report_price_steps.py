"""Price steps: writes the report.

Usage:
    uv run python scripts/report_price_steps.py configs/price/steps_nq.yaml

No PyTorch in this script.
"""

import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.step_report import build_report  # noqa: E402
from src.training.step_config import load_step_configs  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config, price_config = load_step_configs(sys.argv[1], PROJECT_ROOT)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, price_config, PROJECT_ROOT), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
