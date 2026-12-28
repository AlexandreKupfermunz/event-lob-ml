"""Phase 9: checks in a few minutes that the two transformers work on this machine, and gives their speed.

Usage:
    uv run python scripts/check_price_models.py configs/price/weeks_nq.yaml

Same scores on the CPU and on the GPU, and the model can learn a few decisions by heart.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.device import choose_device  # noqa: E402
from src.training.price_check import (LARGEST_DIFFERENCE, LARGEST_LOSS_SHARE, check_model,  # noqa: E402
                                      count_steps_of_pass)
from src.training.price_days import TRAINING, check_roles, list_sessions  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    check_roles(config)
    device = choose_device()
    steps = count_steps_of_pass(config, len(list_sessions(config, TRAINING)))
    is_right = True
    for model_config in config["finetuning"]["models"]:
        difference, first_loss, last_loss, seconds = check_model(config, model_config, PROJECT_ROOT, device)
        print("  {}: difference with the CPU {:.5f}, loss by heart {:.3f} then {:.3f}, about {:.1f} h per pass".format(
            model_config["name"], difference, first_loss, last_loss, seconds * steps / 3600), flush=True)
        if difference > LARGEST_DIFFERENCE or not last_loss < first_loss * LARGEST_LOSS_SHARE:
            is_right = False
    if not is_right:
        print("PROBLEM: do not start the long training.")
        sys.exit(1)
    print("OK: the two models work.")


if __name__ == "__main__":
    main()
