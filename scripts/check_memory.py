"""Phase 8: checks that the model can learn a small piece by heart, in both precisions.

Usage:
    uv run python scripts/check_memory.py configs/training/pretraining.yaml

Run it before the real training. It takes about one minute on the Mac.
"""

import pathlib
import sys
import time

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.weeks import expand_training_weeks  # noqa: E402
from src.training.device import PRECISIONS, choose_device  # noqa: E402
from src.training.memory_check import learn_by_heart  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = expand_training_weeks(yaml.safe_load(handle))
    device = choose_device()
    largest_bits = config["memory_check"]["largest_bits"]
    print("Device:", device)
    is_right = True
    for precision in PRECISIONS:
        start_time = time.time()
        losses = learn_by_heart(config, config["sizes"][0], device, precision, PROJECT_ROOT)
        steps = [0, len(losses) // 4, len(losses) // 2, len(losses) - 1]
        text = ", ".join("{:.2f}".format(losses[step]) for step in steps)
        print("{:8s}  loss in bits: {}  ({:.0f} s)".format(precision, text, time.time() - start_time), flush=True)
        if not losses[-1] < largest_bits:
            is_right = False
    if is_right:
        print("OK: the model can learn by heart.")
    else:
        print("PROBLEM: the last loss must be below", largest_bits, "bits. Do not start the real training.")
        sys.exit(1)


if __name__ == "__main__":
    main()
