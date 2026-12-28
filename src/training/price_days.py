"""Sessions and decisions of phase 9 on several weeks. No PyTorch and no scikit-learn here."""

import datetime

import numpy as np

from src.calendars.contracts import fill_contracts
from src.calendars.weeks import list_week_sessions
from src.eda.day_windows import to_utc_ns
from src.training.decision_rows import keep_training_decisions

TRAINING = "training"
CHOICE = "choice"
TEST = "test"


def list_sessions(config, role):
    """Sessions of the weeks of a role, in the order of the time."""
    names = []
    for sunday in config[role + "_weeks"]:
        names += list_week_sessions(datetime.date.fromisoformat(sunday))
    return names


def check_roles(config):
    """No session can have two roles, and each role comes after the one before."""
    groups = [list_sessions(config, role) for role in [TRAINING, CHOICE, TEST]]
    for earlier, later in zip(groups[:-1], groups[1:]):
        if max(earlier) >= min(later):
            raise ValueError("The weeks are not in order: training, choice, test")


def session_file(config, field, session_name, root):
    """Path of the Parquet file of a session in one of the folders of the config."""
    return root / fill_contracts(config[field], session_name) / (session_name + ".parquet")


def is_compared(config, session_name, times_ns):
    """True for the decisions that every model must predict: part of the day, and one every N seconds."""
    day = datetime.date.fromisoformat(session_name)
    start_ns, end_ns = [to_utc_ns(day, text) for text in config["window"]]
    in_window = (times_ns >= start_ns) & (times_ns < end_ns)
    return in_window & keep_training_decisions(times_ns, config["seconds_between_compared_decisions"])


def prediction_path(config, model_name, horizon, root):
    """File of the probabilities of one model."""
    return root / config["predictions_dir"] / "{}_{}s.npz".format(model_name, horizon)


def write_predictions(path, choice, test, note):
    """choice, test: (times, probabilities [decision, class]). The name is temporary until the file is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name("partial_" + path.name)
    np.savez(temporary_path, choice_times=choice[0], choice=choice[1], test_times=test[0], test=test[1], note=note)
    temporary_path.replace(path)


def read_predictions(path):
    """The content of a file of `write_predictions`."""
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}
