"""Phase 9: logistic regression on the state vectors of the frozen transformer.

A model = the features of one version of phase 6, plus the vector of one transformer (or none).
The mirror rows use the features with the other sign, and the vector of the mirrored messages.
Each fitted model is saved, so a stopped run goes on where it was.
"""

import json
import time

import numpy as np

from src.evaluation.probabilities import naive_probabilities
from src.features.feature_sets import build_matrix, mirror_matrix
from src.models.decision_inputs import to_classes
from src.models.logistic import fit_on_rows
from src.training.baseline_run import (RoundResult, choose_model, load_round_rows, load_training_rows,
                                       read_predictions, training_interval)
from src.training.vector_file import MIRROR, NORMAL, read_vectors

NO_VECTOR = "none"
TRAINED = "trained"               # the transformer of the round. Any other word is the name of a folder


def find_vector_folder(round_config, vectors):
    """Folder of the vectors of a model. Example: "untrained", or "nq_round1_seed2"."""
    if vectors == TRAINED:
        return round_config["trained_vectors"]
    return vectors


def build_rows(config, round_config, model_config, session_name, rows, kind, root):
    """Returns (names, matrix) of one session. kind: NORMAL or MIRROR."""
    names, matrix = build_matrix(rows.features, model_config["version"])
    if kind == MIRROR:
        matrix = mirror_matrix(names, matrix)
    if model_config["vectors"] == NO_VECTOR:
        return names, matrix
    folder = find_vector_folder(round_config, model_config["vectors"])
    vectors = read_vectors(root / config["vectors_dir"], folder, session_name, kind, rows.times_ns)
    names = names + ["state_" + str(place) for place in range(vectors.shape[1])]
    return names, np.concatenate([matrix, vectors], axis=1)


def move_labels(classes, seconds):
    """Placebo: each decision takes the label of the decision `seconds` later. The end takes the start."""
    return np.roll(classes, -seconds)


def load_classes(rows, interval_seconds, moved_seconds):
    """Classes of one session, moved for the placebo. interval_seconds: time between two of these decisions."""
    classes = to_classes(rows.outcomes["label"])
    if moved_seconds == 0:
        return classes
    return move_labels(classes, moved_seconds // interval_seconds)


class ProbingRound:
    """One round and one horizon. moved_seconds = 0: the true labels."""

    def __init__(self, config, round_config, horizon_seconds, moved_seconds, root):
        self.config = config
        self.round_config = round_config
        self.horizon_seconds = horizon_seconds
        self.moved_seconds = moved_seconds
        self.root = root
        self.training = [load_training_rows(config, round_config, name, horizon_seconds, root)
                         for name in round_config["training"]]
        self.validation = load_round_rows(config, round_config, round_config["validation"], horizon_seconds, root)
        self.test = load_round_rows(config, round_config, round_config["test"], horizon_seconds, root)
        self.training_classes = np.concatenate(
            [load_classes(rows, training_interval(config), moved_seconds) for rows in self.training])
        self.validation_classes = load_classes(self.validation, config["decision_interval_seconds"], moved_seconds)
        self.result = RoundResult(self.validation, self.test,
                                  naive_probabilities(self.training_classes, len(self.test.times_ns)),
                                  {}, {}, {}, {}, {})

    def _save_path(self, model_config):
        """File of one fitted model."""
        name = "round{}_{}s_moved{}_{}.npz".format(self.round_config["name"], self.horizon_seconds,
                                                   self.moved_seconds, model_config["name"])
        return self.root / self.config["predictions_dir"] / name

    def _describe(self, model_config):
        """Everything that defines a fitted model."""
        description = {"model": model_config, "round": self.round_config, "penalties": self.config["penalties"],
                       "barrier_multiple": self.config["barrier_multiple"], "vectors_dir": self.config["vectors_dir"]}
        if "seconds_between_training_decisions" in self.config:
            description["seconds_between_training_decisions"] = self.config["seconds_between_training_decisions"]
        return json.dumps(description, sort_keys=True)

    def _fit(self, model_config):
        """Trains one model per penalty, chooses on the validation day, then reads the test day once."""
        parts = []
        for kind in [NORMAL, MIRROR]:
            for name, rows in zip(self.round_config["training"], self.training):
                names, matrix = build_rows(self.config, self.round_config, model_config, name, rows, kind, self.root)
                parts.append(matrix)
        classes = np.concatenate([self.training_classes, 2 - self.training_classes])
        models = fit_on_rows(names, np.concatenate(parts), classes, self.config["penalties"])
        validation_matrix = build_rows(self.config, self.round_config, model_config, self.round_config["validation"],
                                       self.validation, NORMAL, self.root)[1]
        choice, losses = choose_model(models, validation_matrix, self.validation_classes)
        test_matrix = build_rows(self.config, self.round_config, model_config, self.round_config["test"],
                                 self.test, NORMAL, self.root)[1]
        return {
            "choice": choice, "penalties": np.array(list(losses.keys())), "losses": np.array(list(losses.values())),
            "iterations": np.array([int(np.max(model.regression.n_iter_)) for model in models.values()]),
            "validation": models[choice].predict(validation_matrix), "test": models[choice].predict(test_matrix),
            "test_times": self.test.times_ns,
        }

    def _load_or_fit(self, model_config):
        """The saved model, or a new one."""
        path = self._save_path(model_config)
        description = self._describe(model_config)
        if path.exists():
            saved = np.load(path)
            if str(saved["description"]) != description:
                raise ValueError("This file was made with other settings: " + str(path))
            return saved
        fitted = self._fit(model_config)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name("partial_" + path.name)
        np.savez(temporary_path, description=description, **fitted)
        temporary_path.replace(path)
        return fitted

    def add_model(self, model_config):
        """Adds the probabilities of one model to the result."""
        start_time = time.time()
        fitted = self._load_or_fit(model_config)
        name = model_config["name"]
        self.result.choices[name] = float(fitted["choice"])
        self.result.validation_losses[name] = dict(zip(fitted["penalties"].tolist(), fitted["losses"].tolist()))
        self.result.validation_probabilities[name] = fitted["validation"]
        self.result.test_probabilities[name] = fitted["test"]
        # The test loss is not printed here: it is read in the report, once everything is finished.
        print("Round {}, {} s, labels moved by {} s, {}: penalty {}, validation {:.4f}, {} iterations, {:.0f} seconds"
              .format(self.round_config["name"], self.horizon_seconds, self.moved_seconds, name,
                      self.result.choices[name], min(fitted["losses"]), max(fitted["iterations"]),
                      time.time() - start_time), flush=True)

    def add_saved_model(self, saved_config):
        """Adds the test probabilities of a model of phase 6."""
        version = saved_config["version"]
        probabilities = read_predictions(self.root / saved_config["predictions_dir"], self.round_config["name"],
                                         self.horizon_seconds, self.test.times_ns, [version])
        self.result.test_probabilities[saved_config["name"]] = probabilities[version]


def run_true_labels(config, root):
    """The models of phase 9 and the saved models of phase 6. Returns (round, horizon) -> RoundResult."""
    results = {}
    for test_config in config["tests"]:
        horizon = test_config["horizon_seconds"]
        for round_config in config["rounds"]:
            probing = ProbingRound(config, round_config, horizon, 0, root)
            # The saved models first: a missing file stops the script at once, not after an hour.
            for saved_config in config["saved_models"]:
                probing.add_saved_model(saved_config)
            for model_config in config["models"]:
                probing.add_model(model_config)
            results[(round_config["name"], horizon)] = probing.result
    return results


def run_placebo(config, root):
    """The same training, with labels that have no true link with the features. The test labels stay true."""
    results = {}
    horizon = config["placebo"]["horizon_seconds"]
    for round_config in config["rounds"]:
        probing = ProbingRound(config, round_config, horizon, config["placebo"]["moved_seconds"], root)
        for model_config in config["placebo"]["models"]:
            probing.add_model(model_config)
        results[(round_config["name"], horizon)] = probing.result
    return results
