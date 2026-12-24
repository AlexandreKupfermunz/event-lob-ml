"""Phase 9: logistic regressions on the state vectors, placebo, and report.

Usage:
    uv run python scripts/run_probing.py configs/models/nq_probing.yaml

Run `extract_vectors.py` first, and `run_baseline.py` with the two models of phase 6.
Run the same command again to go on after a stop: a finished regression is not fitted again.
No PyTorch in this script: on the Mac, it can block scikit-learn.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.probing_report import build_report  # noqa: E402
from src.training.probing_run import run_placebo, run_true_labels  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    results = run_true_labels(config, PROJECT_ROOT)
    placebo_results = run_placebo(config, PROJECT_ROOT)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, results, placebo_results), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
