"""Phase 9: the same regressions on several transformers of round 1 (3 seeds of NQ alone, and NQ + ES).

Usage:
    uv run python scripts/run_probing_seeds.py configs/models/nq_probing_seeds.yaml

Run `extract_vectors.py` with `configs/training/state_vectors_seeds.yaml` first.
No PyTorch in this script: on the Mac, it can block scikit-learn.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.seed_report import build_seed_report  # noqa: E402
from src.training.probing_run import run_true_labels  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    results = run_true_labels(config, PROJECT_ROOT)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_seed_report(config, results), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
