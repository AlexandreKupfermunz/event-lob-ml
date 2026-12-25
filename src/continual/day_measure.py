"""Loss of one model on one day, with the sums of each block of 15 minutes for the error intervals.

One file per model and day: `<measures_dir>/<model>/<day>.npz`. No PyTorch here, so the report can read them.
"""

import dataclasses
import json
import pathlib

import numpy as np

from src.evaluation.token_loss import LossTable

RUN_FILE = "run.json"


@dataclasses.dataclass
class DayMeasure:
    """block_*: [block of time, 0 = other message or 1 = first message of an event]."""

    table: LossTable
    block_numbers: np.ndarray
    block_counts: np.ndarray
    block_sums: np.ndarray


def measure_path(folder, model_name, day):
    """File of one measure."""
    return pathlib.Path(folder) / model_name / (day + ".npz")


def write_measure(folder, model_name, day, measure, description):
    """Writes a measure. The name is temporary until the file is complete."""
    path = measure_path(folder, model_name, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = pathlib.Path(str(path) + ".partial")
    names = {"fields": measure.table.field_names, "markets": measure.table.market_names,
             "windows": measure.table.window_names, "description": description}
    with open(temporary_path, "wb") as handle:
        np.savez(handle, counts=measure.table.counts, sums=measure.table.sums, block_numbers=measure.block_numbers,
                 block_counts=measure.block_counts, block_sums=measure.block_sums, names=json.dumps(names))
    temporary_path.replace(path)


def read_measure(folder, model_name, day):
    """Returns (DayMeasure, description of the model)."""
    with np.load(measure_path(folder, model_name, day)) as saved:
        names = json.loads(str(saved["names"]))
        table = LossTable(names["fields"], names["markets"], names["windows"])
        table.counts = saved["counts"]
        table.sums = saved["sums"]
        measure = DayMeasure(table, saved["block_numbers"], saved["block_counts"], saved["block_sums"])
    return measure, names["description"]


def write_run(folder, model_name, content):
    """Steps and minutes of the training of a model."""
    path = pathlib.Path(folder) / model_name / RUN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


def read_run(folder, model_name):
    """Reads what `write_run` wrote."""
    return json.loads((pathlib.Path(folder) / model_name / RUN_FILE).read_text(encoding="utf-8"))
