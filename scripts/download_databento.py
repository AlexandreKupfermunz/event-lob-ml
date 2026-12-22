"""Estimates then downloads a config from configs/downloads/.

Usage:
    uv run python scripts/download_databento.py configs/downloads/nq_prototype_week.yaml
    uv run python scripts/download_databento.py configs/downloads/nq_prototype_week.yaml --estimate-only

Steps:
  1. Free estimate (cost, size, number of messages) for each schema.
  2. Prints the total and asks for confirmation (type "yes").
  3. Downloads only the missing files, with batch jobs (paid once, resumable).
  4. sha256 + line in data/raw/MANIFEST.csv.
"""

import os
import pathlib
import sys

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion import databento_download  # noqa: E402

RAW_ROOT = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_ROOT / "MANIFEST.csv"


def load_config(config_path):
    """Reads the download YAML config."""
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def create_client():
    """Creates the Databento client from the key in .env."""
    import databento

    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.environ.get("DATABENTO_API_KEY", "")
    if api_key == "":
        print("Missing key: create a .env file at the repo root with the line DATABENTO_API_KEY=your_key")
        sys.exit(1)
    return databento.Historical(api_key)


def print_estimates(estimates):
    """Prints a small table of estimates and returns the total cost."""
    total_cost = 0.0
    print("\nSchema       Cost ($)      Billable size (GB)    Messages")
    for estimate in estimates:
        print(
            estimate["schema"].ljust(12),
            ("%.2f" % estimate["cost_usd"]).rjust(9),
            ("%.3f" % estimate["billable_gb"]).rjust(20),
            ("{:,}".format(estimate["record_count"])).rjust(14),
        )
        total_cost = total_cost + estimate["cost_usd"]
    print("TOTAL".ljust(12), ("%.2f" % total_cost).rjust(9), "$\n")
    return total_cost


def user_confirms():
    """Asks for an explicit confirmation. Only "yes" starts the download."""
    answer = input("Start the download? Type yes to confirm: ")
    if answer.strip().lower() == "yes":
        return True
    else:
        return False


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    config = load_config(sys.argv[1])
    estimate_only = "--estimate-only" in sys.argv
    client = create_client()

    estimates = []
    for request in config["requests"]:
        estimate = databento_download.estimate_request(
            client, config["dataset"], request["schema"], config["symbols"],
            config["stype_in"], config["start"], config["end"],
        )
        estimates.append(estimate)
    print_estimates(estimates)

    if estimate_only:
        print("--estimate-only mode: nothing is downloaded.")
        return
    if not user_confirms():
        print("Cancelled. Nothing was downloaded.")
        return

    for estimate in estimates:
        schema = estimate["schema"]
        output_path = databento_download.build_raw_path(
            RAW_ROOT, config["dataset"], schema, config["symbols"],
            config["start"], config["end"],
        )
        if output_path.exists():
            print("Already there, skipping:", output_path)
            continue
        print("Downloading", schema, "->", output_path)
        databento_download.download_request(
            client, config["dataset"], schema, config["symbols"],
            config["stype_in"], config["start"], config["end"], output_path,
        )
        row = databento_download.make_manifest_row(
            config["dataset"], schema, config["symbols"],
            config["start"], config["end"], output_path, estimate["cost_usd"],
        )
        databento_download.append_to_manifest(MANIFEST_PATH, row)
        print("  OK,", row["bytes_on_disk"], "bytes on disk")

    print("\nDone. Write down the real cost shown in the Databento portal (Billing page).")


if __name__ == "__main__":
    main()
