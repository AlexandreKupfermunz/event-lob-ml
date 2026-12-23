"""Phase 8: measures how fast this machine trains the transformer, and writes the report.

Usage:
    uv run python scripts/measure_speed.py configs/training/speed_test.yaml

Run `build_tokens.py` first. Close the heavy applications and plug the charger in.
"""

import pathlib
import platform
import sys
import time

import torch
import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer.token_file import open_session  # noqa: E402
from src.tokenizer.vocabulary import load_vocabulary  # noqa: E402
from src.training.device import choose_device  # noqa: E402
from src.training.speed_report import build_report  # noqa: E402
from src.training.speed_test import SpeedTest  # noqa: E402
from src.training.stream_fields import find_stream_rows  # noqa: E402


def list_cases(config):
    """All the cases: (size, context, messages per step, precision)."""
    sizes = {size["name"]: size for size in config["sizes"]}
    cases = []
    for size in config["sizes"]:
        for context_length in config["contexts"]:
            for precision in config["precisions"]:
                cases.append((size, context_length, config["messages_per_step"], precision))
    for case in config["larger_steps"]:
        cases.append((sizes[case["size"]], case["context"], case["messages_per_step"], case["precision"]))
    return cases


def main():
    """Script entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    with open(sys.argv[1], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    device = choose_device()
    machine = "{}, PyTorch {}, device {}".format(platform.platform(), torch.__version__, device)
    print(machine, flush=True)
    vocabulary_path = PROJECT_ROOT / config["vocabulary_path"]
    vocabulary = load_vocabulary(vocabulary_path)
    tokens, _ = open_session(PROJECT_ROOT / config["tokens_dir"], config["session"], vocabulary_path)
    rows = find_stream_rows(tokens, vocabulary, config["stream"])
    test = SpeedTest(config, tokens, rows, vocabulary, device)
    report_path = PROJECT_ROOT / config["report_path"]
    start_time = time.time()

    problems = test.check_device(config["sizes"][0], config["contexts"][0])
    print("Check of the device:", problems or "OK", flush=True)
    results = []
    for size, context_length, messages_per_step, precision in list_cases(config):
        result = test.run_case(size, context_length, messages_per_step, precision)
        results.append(result)
        print("{:7s} context {:5d} x {:3d}  {:8s}  {:9,.0f} messages/s  {:5.1f} GB  {}".format(
            result.size_name, context_length, result.batch_size, precision, result.training_speed,
            result.memory_gb, result.problem), flush=True)
        report_path.write_text(build_report(config, machine, problems, results, [], False), encoding="utf-8")

    long_case = config["long_case"]
    print("Without a break:", long_case["seconds"], "seconds", flush=True)
    size = {size["name"]: size for size in config["sizes"]}[long_case["size"]]
    long_speeds = test.run_long_case(size, long_case["context"], config["messages_per_step"],
                                     long_case["precision"], long_case["seconds"], long_case["parts"])
    print("  " + ", ".join("{:,.0f}".format(speed) for speed in long_speeds), "messages/s")
    report_path.write_text(build_report(config, machine, problems, results, long_speeds, True), encoding="utf-8")
    print("Report:", report_path, round((time.time() - start_time) / 60, 1), "minutes")


if __name__ == "__main__":
    main()
