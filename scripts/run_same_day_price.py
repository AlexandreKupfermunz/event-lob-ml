"""Same-day test on the price: the fine-tuned transformer goes on learning during the week.

Usage:
    caffeinate -i uv run python scripts/run_same_day_price.py configs/continual/same_day_price.yaml

Run the same command again to go on after a stop: about 4 minutes are lost.
No scikit-learn and no LightGBM in this script: on the Mac, they can block PyTorch.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.continual.price_experiment import PriceExperiment  # noqa: E402
from src.training.device import choose_device  # noqa: E402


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
    device = choose_device()
    print("Device", device, flush=True)
    try:
        PriceExperiment(config, price_config, PROJECT_ROOT, device).run()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on from the last save.")
        sys.exit(1)
    print("Finished")


if __name__ == "__main__":
    main()
