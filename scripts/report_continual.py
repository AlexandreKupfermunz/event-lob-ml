"""Phase 10: writes the report, from the measures saved by `run_continual.py`.

Usage:
    uv run python scripts/report_continual.py configs/continual/prototype.yaml
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.continual_report import build_report, list_missing_measures  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    folder = PROJECT_ROOT / config["measures_dir"]
    missing = list_missing_measures(config, folder)
    if len(missing) > 0:
        print("{} measures are missing: run run_continual.py first.".format(len(missing)))
        sys.exit(1)
    report_path = PROJECT_ROOT / config["report_path"]
    report_path.write_text(build_report(config, folder), encoding="utf-8")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
