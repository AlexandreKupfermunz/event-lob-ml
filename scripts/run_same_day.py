"""Same-day learning test: does the model learn today what helps it to predict today?

Usage:
    uv run python scripts/run_same_day.py configs/continual/same_day.yaml

Run the same command again to go on after a stop: a few minutes are lost at most.
No scikit-learn and no LightGBM in this script: on the Mac, they can block PyTorch.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.continual.same_day_experiment import SameDayExperiment  # noqa: E402
from src.training.device import choose_device  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    device = choose_device()
    print("Device", device, flush=True)
    try:
        SameDayExperiment(config, PROJECT_ROOT, device).run()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on from the last save.")
        sys.exit(1)
    print("Finished")


if __name__ == "__main__":
    main()
