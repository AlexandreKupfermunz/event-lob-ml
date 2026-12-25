"""Trains the versions of one kind of model on each round, and keeps what the report needs."""

import dataclasses
import datetime
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.calendars.contracts import fill_contracts
from src.eda.day_windows import to_utc_ns
from src.evaluation.probabilities import mean_log_loss, naive_probabilities
from src.features.feature_sets import build_matrix
from src.models.boosting import fit_boosting_models
from src.models.decision_inputs import to_classes
from src.models.logistic import fit_logistic_models
from src.training.decision_rows import keep_rows, keep_training_decisions, load_session_rows


@dataclasses.dataclass
class RoundResult:
    """One round and one horizon. The probabilities have one entry per version."""

    validation: object                    # DecisionRows
    test: object                          # DecisionRows
    naive: np.ndarray                     # frequencies of the training days, one row per test decision
    validation_probabilities: dict
    test_probabilities: dict
    choices: dict                         # version -> chosen setting
    validation_losses: dict               # version -> {setting: log loss}
    models: dict                          # version -> chosen model


def rows_in_window(times_ns, session_name, window):
    """True for the decisions of one part of the day. window: ["09:30", "16:00"]."""
    day = datetime.date.fromisoformat(session_name)
    return (times_ns >= to_utc_ns(day, window[0])) & (times_ns < to_utc_ns(day, window[1]))


def load_round_rows(config, round_config, session_name, horizon_seconds, root):
    """Rows of one session, with the labels of this round."""
    file_name = session_name + ".parquet"
    return load_session_rows(
        root / fill_contracts(config["features_dir"], session_name) / file_name,
        root / fill_contracts(round_config["labels_dir"], session_name) / file_name,
        horizon_seconds, config["barrier_multiple"],
    )


def training_interval(config):
    """Seconds between two training decisions. Without the setting: all the decisions, as in phases 6 and 9."""
    return config.get("seconds_between_training_decisions", config["decision_interval_seconds"])


def load_training_rows(config, round_config, session_name, horizon_seconds, root):
    """Rows of one training session. The validation and the test always keep all their decisions."""
    rows = load_round_rows(config, round_config, session_name, horizon_seconds, root)
    if training_interval(config) == config["decision_interval_seconds"]:
        return rows
    return keep_rows(rows, keep_training_decisions(rows.times_ns, training_interval(config)))


def fit_models(config, names, training, validation, horizon_seconds):
    """One model per setting. training and validation: (matrix, classes)."""
    if config["model"] == "logistic":
        return fit_logistic_models(names, training[0], training[1], config["penalties"])
    elif config["model"] == "lightgbm":
        return fit_boosting_models(names, training, validation, config["boosting"], horizon_seconds,
                                   training_interval(config))
    else:
        raise ValueError("Unknown model: " + config["model"])


def choose_model(models, validation_matrix, validation_classes):
    """The setting with the best log loss on the validation day. Returns (setting, all the losses)."""
    losses = {}
    for setting, model in models.items():
        losses[setting] = mean_log_loss(model.predict(validation_matrix), validation_classes)
    return min(losses, key=losses.get), losses


def run_round(config, round_config, horizon_seconds, root):
    """Trains every version. The test day is only read by the chosen model."""
    training = [load_training_rows(config, round_config, name, horizon_seconds, root)
                for name in round_config["training"]]
    validation = load_round_rows(config, round_config, round_config["validation"], horizon_seconds, root)
    test = load_round_rows(config, round_config, round_config["test"], horizon_seconds, root)
    training_classes = np.concatenate([to_classes(rows.outcomes["label"]) for rows in training])
    validation_classes = to_classes(validation.outcomes["label"])
    result = RoundResult(validation, test, naive_probabilities(training_classes, len(test.times_ns)),
                         {}, {}, {}, {}, {})
    for version in config["versions"]:
        start_time = time.time()
        names = build_matrix(training[0].features, version)[0]
        matrix = np.concatenate([build_matrix(rows.features, version)[1] for rows in training])
        validation_matrix = build_matrix(validation.features, version)[1]
        models = fit_models(config, names, (matrix, training_classes), (validation_matrix, validation_classes),
                            horizon_seconds)
        choice, losses = choose_model(models, validation_matrix, validation_classes)
        result.choices[version] = choice
        result.validation_losses[version] = losses
        result.models[version] = models[choice]
        result.validation_probabilities[version] = models[choice].predict(validation_matrix)
        result.test_probabilities[version] = models[choice].predict(build_matrix(test.features, version)[1])
        print("Round", round_config["name"], "horizon", horizon_seconds, "version", version, "setting", choice,
              round(time.time() - start_time, 1), "seconds", flush=True)
    return result


def prediction_path(folder, round_name, horizon_seconds):
    """File of the probabilities of one round and one horizon."""
    return folder / ("round" + round_name + "_" + str(horizon_seconds) + "s.parquet")


def write_predictions(folder, round_name, horizon_seconds, result):
    """Keeps the probabilities of the test day, for the later comparisons and checks."""
    folder.mkdir(parents=True, exist_ok=True)
    columns = {"decision_ts_ns": result.test.times_ns}
    for version, probabilities in result.test_probabilities.items():
        for place, name in enumerate(["down", "neither", "up"]):
            columns["v" + str(version) + "_" + name] = probabilities[:, place]
    path = prediction_path(folder, round_name, horizon_seconds)
    pq.write_table(pa.table(columns), path, compression="zstd")


def read_predictions(folder, round_name, horizon_seconds, times_ns, versions):
    """Probabilities of another model, for the same decisions. Returns version -> probabilities."""
    path = prediction_path(folder, round_name, horizon_seconds)
    table = pq.read_table(path)
    if not np.array_equal(table["decision_ts_ns"].to_numpy(), times_ns):
        raise ValueError("The other model does not have the same decisions: " + str(path))
    probabilities = {}
    for version in versions:
        columns = [table["v" + str(version) + "_" + name].to_numpy() for name in ["down", "neither", "up"]]
        probabilities[version] = np.column_stack(columns)
    return probabilities
