"""Phase 9: writes the state vector of the frozen transformers at each decision.

Usage:
    uv run python scripts/extract_vectors.py configs/training/state_vectors.yaml

Run the same command again to go on after a stop: at most one session is computed again.
"""

import pathlib
import sys

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.device import choose_device  # noqa: E402
from src.training.state_vectors import VectorExtraction  # noqa: E402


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
        for model_config in config["models"]:
            VectorExtraction(config, model_config, PROJECT_ROOT, device).run()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on.")
        sys.exit(1)
    print("Finished:", PROJECT_ROOT / config["vectors_dir"])


if __name__ == "__main__":
    main()
