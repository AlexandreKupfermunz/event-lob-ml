"""Reference models of phase 9 on several weeks: logistic regression and LightGBM, without transformer.

Training: one decision every 5 seconds of the training weeks. The settings are chosen on the choice week, whole
session. The test weeks are only read by the chosen model of each version.
"""

import gc
import time

import numpy as np

from src.features.feature_sets import build_matrix
from src.features.price_features import add_price_features
from src.models.decision_inputs import to_classes
from src.training.baseline_run import choose_model, fit_models
from src.training.decision_rows import keep_rows, keep_training_decisions, load_session_rows
from src.training.price_days import (CHOICE, TEST, TRAINING, is_compared, list_sessions, prediction_path,
                                     session_file, write_predictions)

LOGISTIC = "logistic"
LIGHTGBM = "lightgbm"
MODEL_KINDS = [LOGISTIC, LIGHTGBM]


def name_reference(kind, version):
    """Example: logistic_v3."""
    return kind + "_v" + str(version)


def load_rows(config, session_name, horizon, root):
    """Features, new features and labels of one session, one row per second."""
    rows = load_session_rows(session_file(config, "features_dir", session_name, root),
                             session_file(config, "labels_dir", session_name, root), horizon,
                             config["barrier_multiple"])
    return add_price_features(rows, session_file(config, "price_features_dir", session_name, root))


class ReferenceData:
    """Rows of every role for one horizon. Only the features of the versions are kept."""

    def __init__(self, config, horizon, root):
        self.config = config
        spacing = config["reference"]["seconds_between_training_decisions"]
        self.matrices = {}
        self.names = {}
        self.classes = {}
        self.times = {}
        for role in [TRAINING, CHOICE, TEST]:
            parts = {version: [] for version in config["reference"]["versions"]}
            classes = []
            times = []
            compared = []
            for session_name in list_sessions(config, role):
                rows = load_rows(config, session_name, horizon, root)
                if role == TEST:
                    rows = keep_rows(rows, is_compared(config, session_name, rows.times_ns))
                else:
                    rows = keep_rows(rows, keep_training_decisions(rows.times_ns, spacing))
                for version in parts:
                    self.names[version], matrix = build_matrix(rows.features, version)
                    parts[version].append(matrix)
                classes.append(to_classes(rows.outcomes["label"]))
                times.append(rows.times_ns)
                compared.append(is_compared(config, session_name, rows.times_ns))
            self.matrices[role] = {version: np.concatenate(matrices) for version, matrices in parts.items()}
            self.classes[role] = np.concatenate(classes)
            self.times[role] = np.concatenate(times)
            if role == CHOICE:
                self.is_compared = np.concatenate(compared)


def model_config(config, kind):
    """The settings, as the code of phase 6 wants them."""
    reference = config["reference"]
    return {"model": kind, "penalties": reference["penalties"], "boosting": reference["boosting"],
            "decision_interval_seconds": 1,
            "seconds_between_training_decisions": reference["seconds_between_training_decisions"]}


def run_version(config, data, kind, version, horizon, path):
    """Trains every setting, keeps the best one, and writes its probabilities."""
    start_time = time.time()
    matrices = {role: data.matrices[role][version] for role in [TRAINING, CHOICE, TEST]}
    models = fit_models(model_config(config, kind), data.names[version], (matrices[TRAINING], data.classes[TRAINING]),
                        (matrices[CHOICE], data.classes[CHOICE]), horizon)
    setting, losses = choose_model(models, matrices[CHOICE], data.classes[CHOICE])
    chosen = models[setting]
    choice = (data.times[CHOICE][data.is_compared], chosen.predict(matrices[CHOICE][data.is_compared]))
    test = (data.times[TEST], chosen.predict(matrices[TEST]))
    tries = "; ".join("{}: {:.4f}".format(name, loss) for name, loss in losses.items())
    write_predictions(path, choice, test, "{} ({})".format(setting, tries))
    print("  {} at {} s: {}, {:.0f} seconds".format(name_reference(kind, version), horizon, setting,
                                                     time.time() - start_time), flush=True)


def run_references(config, root):
    """Every reference model that is missing."""
    for horizon in config["horizons"]:
        missing = []
        for kind in MODEL_KINDS:
            for version in config["reference"]["versions"]:
                path = prediction_path(config, name_reference(kind, version), horizon, root)
                if not path.exists():
                    missing.append((kind, version, path))
        if len(missing) == 0:
            print("  references at {} s: already done".format(horizon), flush=True)
            continue
        data = ReferenceData(config, horizon, root)
        print("  {:,} training decisions at {} s".format(len(data.classes[TRAINING]), horizon), flush=True)
        for kind, version, path in missing:
            run_version(config, data, kind, version, horizon, path)
        del data
        gc.collect()
