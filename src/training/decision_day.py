"""Decisions of one session for the fine-tuning: classes, base features and messages. No scikit-learn.

A training decision needs a label at every horizon. The last minute of a session has a label at 10 s but
not at 1 min: it is not used for the training, but it is predicted at 10 s, as in phase 6.
"""

import numpy as np

from src.calendars.contracts import fill_contracts
from src.features.feature_sets import build_matrix
from src.models.decision_inputs import Scaler, prepare_for_a_line, to_classes
from src.training.decision_rows import load_session_rows

BASE_VERSION = 0


class DecisionDay:
    """Labels and base features of one session, for each horizon."""

    def __init__(self, config, round_config, session_name, root):
        file_name = session_name + ".parquet"
        self.session_name = session_name
        self.horizons = config["horizons"]
        self.times = {}
        self.classes = {}
        self.features = {}
        features_path = root / fill_contracts(config["features_dir"], session_name) / file_name
        labels_path = root / fill_contracts(round_config["labels_dir"], session_name) / file_name
        for horizon in self.horizons:
            rows = load_session_rows(features_path, labels_path, horizon, config["barrier_multiple"])
            names, matrix = build_matrix(rows.features, BASE_VERSION)
            self.times[horizon] = rows.times_ns
            self.classes[horizon] = to_classes(rows.outcomes["label"])
            self.features[horizon] = prepare_for_a_line(names, matrix).astype(np.float64)

    def common_times(self):
        """Decisions with a label at every horizon."""
        times = self.times[self.horizons[0]]
        for horizon in self.horizons[1:]:
            times = np.intersect1d(times, self.times[horizon])
        return times

    def take(self, times_ns):
        """Returns (classes [decision, horizon], features [decision, horizon, feature]) of these decisions."""
        classes = []
        features = []
        for horizon in self.horizons:
            rows = np.minimum(np.searchsorted(self.times[horizon], times_ns), len(self.times[horizon]) - 1)
            if not np.array_equal(self.times[horizon][rows], times_ns):
                raise ValueError("A decision has no label at " + str(horizon) + " s")
            classes.append(self.classes[horizon][rows])
            features.append(self.features[horizon][rows])
        return np.stack(classes, axis=1), np.stack(features, axis=1)


def fit_scalers(days):
    """One scaler per horizon, from the training days only."""
    scalers = []
    for place in range(len(days[0].horizons)):
        rows = [day.take(day.common_times())[1][:, place] for day in days]
        scalers.append(Scaler(np.concatenate(rows)))
    return scalers


def scale_features(scalers, features):
    """features: [decision, horizon, feature]."""
    scaled = [scaler.transform(features[:, place]) for place, scaler in enumerate(scalers)]
    return np.stack(scaled, axis=1).astype(np.float32)


def draw_examples(decision_counts, spacing, seed, pass_number):
    """Examples of one pass, shuffled: [example, (day, is mirrored, decision)].

    One decision every `spacing` seconds, normal and mirrored. The start changes at each pass.
    """
    generator = np.random.default_rng([seed, pass_number])
    examples = []
    for day, decision_count in enumerate(decision_counts):
        decisions = np.arange(generator.integers(0, spacing), decision_count, spacing)
        for is_mirrored in [0, 1]:
            columns = [np.full(len(decisions), day), np.full(len(decisions), is_mirrored), decisions]
            examples.append(np.stack(columns, axis=1))
    examples = np.concatenate(examples)
    generator.shuffle(examples)
    return examples
