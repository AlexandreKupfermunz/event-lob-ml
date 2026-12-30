"""Files of the price steps: one per session, with every decision of the label file."""

import numpy as np

from src.calendars.contracts import fill_contracts
from src.eda.quotes import load_quotes
from src.labels.price_path import PricePath
from src.labels.price_steps import Steps, find_steps
from src.training.decision_rows import load_labels
from src.training.price_days import session_file

FIELDS = ["times_ns", "counts", "is_up", "time_shares", "overshoots"]


def step_path(config, session_name, root):
    """File of one session."""
    return root / fill_contracts(config["steps_dir"], session_name) / (session_name + ".npz")


def write_session_steps(config, session_name, root):
    """Computes and writes the steps of a session. Returns False if the file was already there."""
    output_path = step_path(config, session_name, root)
    if output_path.exists():
        return False
    path = PricePath(load_quotes(session_file(config, "states_dir", session_name, root)))
    arrays = {}
    for horizon in config["horizons"]:
        labels = load_labels(session_file(config, "labels_dir", session_name, root), horizon,
                             config["barrier_multiple"])
        steps = find_steps(path, labels["decision_ts_ns"], labels["mid_ticks"], labels["barrier_ticks"], horizon)
        differences = np.count_nonzero(steps.labels() != labels["label"])
        if differences > 0:
            raise ValueError("{}, {} s: the steps do not give {} labels back".format(
                session_name, horizon, differences))
        for field in FIELDS:
            arrays["{}_{}".format(field, horizon)] = getattr(steps, field)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name("partial_" + output_path.name)
    np.savez(temporary_path, **arrays)
    temporary_path.replace(output_path)
    return True


def read_session_steps(config, session_name, horizon, root):
    """The steps of a session at one horizon."""
    with np.load(step_path(config, session_name, root)) as saved:
        return Steps(*[saved["{}_{}".format(field, horizon)] for field in FIELDS])
