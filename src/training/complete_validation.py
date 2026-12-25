"""The kept model on every message of every validation day, once the training is finished.

One file per day: `complete/<day>.pt`. A day that is already measured is not measured again.
About 12 minutes for 10 days. One day at a time is in memory.
"""

import time

import torch

from src.eda.day_windows import build_window_names
from src.evaluation.token_loss import LossTable
from src.tokenizer.vocabulary import load_vocabulary
from src.training.message_validation import ValidationDay
from src.training.pretraining_run import (BEST_FILE, MessageSession, build_model, describe_run, find_size, load_file,
                                          save_file)
from src.training.stream_fields import list_target_fields

COMPLETE_FOLDER = "complete"


def find_folder(config, size_name, project_root):
    """Folder of one training."""
    return project_root / config["checkpoint_dir"] / size_name


def load_best(config, size_name, project_root):
    """The kept weights. A save made with other settings is refused."""
    best = load_file(find_folder(config, size_name, project_root) / BEST_FILE)
    if best["description"] != describe_run(config, find_size(config, size_name)):
        raise ValueError("This folder has a training with other settings")
    return best


def measure_complete_days(config, size_name, project_root, device):
    """Measures the days that are missing."""
    best = load_best(config, size_name, project_root)
    folder = find_folder(config, size_name, project_root) / COMPLETE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    model = None
    for day_name in config["validation_days"]:
        path = folder / (day_name + ".pt")
        if path.exists() and load_file(path)["step"] == best["step"]:
            continue
        start_time = time.time()
        session = MessageSession(config, day_name, project_root)
        if model is None:
            model = build_model(config, find_size(config, size_name), session.vocabulary)
            model.load_state_dict(best["model"])
            model.to(device)
        table, _ = ValidationDay(config, session, day_name, config["stream"]).measure(model, device,
                                                                                    config["precision"])
        save_file({"step": best["step"], "counts": torch.from_numpy(table.counts),
                   "sums": torch.from_numpy(table.sums)}, path)
        print("  {}: {:.3f} bits, {:,} messages, {:.0f} seconds".format(
            day_name, table.total(), table.message_count(), time.time() - start_time), flush=True)


def read_complete_days(config, size_name, project_root):
    """day -> LossTable, for the days that are measured."""
    folder = find_folder(config, size_name, project_root) / COMPLETE_FOLDER
    step = load_best(config, size_name, project_root)["step"]
    vocabulary = load_vocabulary(project_root / config["vocabulary_path"])
    tables = {}
    for day_name in config["validation_days"]:
        path = folder / (day_name + ".pt")
        if path.exists():
            saved = load_file(path)
            if saved["step"] == step:
                table = LossTable(list_target_fields(config["stream"]), vocabulary.market_names,
                                  build_window_names(config["windows"]))
                table.counts = saved["counts"].numpy()
                table.sums = saved["sums"].numpy()
                tables[day_name] = table
    return tables
