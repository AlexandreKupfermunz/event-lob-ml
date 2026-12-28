"""Phase 9: fine-tuning of the transformer on several weeks, without and with the summaries.

Usage:
    uv run python scripts/run_price_finetuning.py configs/price/weeks_nq.yaml

Run it again to go on after a stop: at most one eighth of a pass is lost.
No scikit-learn and no LightGBM in this script: on the Mac, they can block PyTorch.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.event_transformer import count_parameters  # noqa: E402
from src.training.device import choose_device  # noqa: E402
from src.training.price_days import check_roles  # noqa: E402
from src.training.price_finetuning import PriceFineTuning  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    check_roles(config)
    device = choose_device()
    print("Device", device, flush=True)
    try:
        for model_config in config["finetuning"]["models"]:
            run = PriceFineTuning(config, model_config, PROJECT_ROOT, device)
            print("{}: {:,} parameters".format(run.name, count_parameters(run.model)), flush=True)
            if run.restore():
                print("  going on from step {:,}".format(run.step), flush=True)
            run.train()
            run.write_predictions()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on from the last save.")
        sys.exit(1)
    print("Finished")


if __name__ == "__main__":
    main()
