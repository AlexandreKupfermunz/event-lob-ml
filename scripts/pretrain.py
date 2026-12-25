"""Phase 8: pre-trains one size of the transformer. Run the same command again to go on after a stop.

Usage:
    uv run python scripts/pretrain.py configs/training/pretraining.yaml small
    uv run python scripts/pretrain.py configs/training/pretraining.yaml medium

    caffeinate -i uv run python scripts/pretrain.py configs/training/weeks_nq_2passes.yaml medium

Run `check_memory.py` first. Ctrl+C stops it. With `steps_between_saves: 1000`, at most 4 minutes are lost.
With several validation days, all their messages are measured at the end.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calendars.weeks import expand_training_weeks  # noqa: E402
from src.models.event_transformer import count_parameters  # noqa: E402
from src.training.complete_validation import measure_complete_days  # noqa: E402
from src.training.device import choose_device  # noqa: E402
from src.training.pretraining_run import Pretraining  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = expand_training_weeks(yaml.safe_load(handle))
    device = choose_device()
    training = Pretraining(config, sys.argv[2], PROJECT_ROOT, device)
    print("Model {}: {:,} parameters, device {}".format(sys.argv[2], count_parameters(training.model), device))
    if training.restore():
        print("Going on from step {:,}, {} measures done".format(training.step, len(training.history)), flush=True)
    try:
        training.run()
        if "validation_days" in config:
            print("Every message of the validation days, with the kept model", flush=True)
            measure_complete_days(config, sys.argv[2], PROJECT_ROOT, device)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on from the last save.")
        sys.exit(1)
    print("Finished after {:,} steps. Best validation loss: {:.3f} bits".format(
        training.step, training.stop_rule.best_loss))


if __name__ == "__main__":
    main()
