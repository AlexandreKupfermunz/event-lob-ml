"""Price steps: checks in a few minutes, before the long training.

Usage:
    uv run python scripts/check_price_steps.py configs/price/steps_nq.yaml

1. A writer without any information must give back the shares of the labels.
2. The complete model gives the same loss on the CPU and on the GPU, learns a few decisions by heart, and its speed.
"""

import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.device import choose_device  # noqa: E402
from src.training.price_check import count_steps_of_pass  # noqa: E402
from src.training.price_days import CHOICE, TEST, TRAINING, check_roles, list_sessions  # noqa: E402
from src.training.step_check import (LARGEST_HEART_SHARE, LARGEST_LOSS_DIFFERENCE, EmptyWriter,  # noqa: E402
                                     check_complete_model, share_loss)
from src.training.step_config import load_step_configs  # noqa: E402

SESSION_SECONDS = 82_000
WINDOW_SECONDS = 6.5 * 3600


def check_empty_writers(config, device):
    """True if the way of writing loses almost nothing at each horizon."""
    is_right = True
    for horizon in config["horizons"]:
        writer = EmptyWriter(config, horizon, PROJECT_ROOT, device)
        writer.train()
        real, written = writer.compare_shares()
        lost = share_loss(real, written)
        print("  {} s, down / neither / up: real {}, written {}, lost {:.3f} point (limit {:.1f})".format(
            horizon, " / ".join("{:.1%}".format(value) for value in real),
            " / ".join("{:.1%}".format(value) for value in written), 100 * lost,
            100 * config["empty_check"]["largest_loss"]), flush=True)
        if lost > config["empty_check"]["largest_loss"]:
            is_right = False
    return is_right


def estimate_hours(config, found):
    """Hours of the training with its controls, and hours of the predictions."""
    settings = config["finetuning"]
    batch = settings["decisions_per_step"]
    training = count_steps_of_pass(config, len(list_sessions(config, TRAINING))) * found["training_seconds"]
    choice_days = len(list_sessions(config, CHOICE))
    control = choice_days * SESSION_SECONDS / settings["seconds_between_choice_decisions"] / batch
    control = control * found["prediction_seconds"]["futures_per_control"]
    compared_days = choice_days + len(list_sessions(config, TEST))
    compared = compared_days * WINDOW_SECONDS / config["seconds_between_compared_decisions"] / batch
    prediction = compared * found["prediction_seconds"]["futures"] * len(config["horizons"])
    training = settings["most_passes"] * (training + settings["measures_per_pass"] * control)
    return training / 3600, prediction / 3600


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config, _ = load_step_configs(sys.argv[1], PROJECT_ROOT)
    check_roles(config)
    device = choose_device()
    if (PROJECT_ROOT / config["checkpoint_dir"] / "steps" / "last.pt").exists():
        print("  the long training has started: checks already done")
        return
    is_right = check_empty_writers(config, device)
    found = check_complete_model(config, PROJECT_ROOT, device)
    training_hours, prediction_hours = estimate_hours(config, found)
    print("  complete model: difference with the CPU {:.5f} nat, loss by heart {:.3f} then {:.3f}".format(
        found["difference"], found["first_loss"], found["last_loss"]))
    print("  about {:.1f} h of training with its controls, then {:.1f} h of predictions".format(
        training_hours, prediction_hours), flush=True)
    if found["difference"] > LARGEST_LOSS_DIFFERENCE:
        is_right = False
    if not found["last_loss"] < found["first_loss"] * LARGEST_HEART_SHARE:
        is_right = False
    if not is_right:
        print("PROBLEM: do not start the long training.")
        sys.exit(1)
    print("OK: the price steps work.")


if __name__ == "__main__":
    main()
