"""Price steps: fine-tuning of the transformer with summaries, which writes the future step by step.

Usage:
    uv run python scripts/run_price_step_finetuning.py configs/price/steps_nq.yaml

Run it again to go on after a stop: at most one eighth of a pass is lost.
No scikit-learn and no LightGBM in this script: on the Mac, they can block PyTorch.
"""

import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.event_transformer import count_parameters  # noqa: E402
from src.training.device import choose_device  # noqa: E402
from src.training.price_days import check_roles  # noqa: E402
from src.training.step_config import load_step_configs  # noqa: E402
from src.training.step_finetuning import StepFineTuning  # noqa: E402


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    config, _ = load_step_configs(sys.argv[1], PROJECT_ROOT)
    check_roles(config)
    device = choose_device()
    print("Device", device, flush=True)
    try:
        run = StepFineTuning(config, config["finetuning"]["models"][0], PROJECT_ROOT, device)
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
