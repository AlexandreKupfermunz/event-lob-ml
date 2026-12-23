"""LightGBM: many small trees, each one corrects the mistakes of the trees before.

One tree asks a few yes / no questions. Example: "is the market fast?", then "is the spread below
3 ticks?". So it can learn that a feature matters only in some situations, which a line cannot.

The danger is to learn the training days by heart. Three protections:
- few leaves: a tree asks only a few questions,
- large leaves: each answer must cover at least 50 or 200 windows that do not overlap,
- early stopping: no new tree when the validation day does not get better.
"""

import lightgbm

from src.models.logistic import add_mirror_rows

CLASS_COUNT = 3
MIRROR_COPIES = 2             # the row and its mirror are one single observation


class BoostingModel:
    """The trees of one version, for one setting."""

    def __init__(self, names, booster):
        self.names = names
        self.booster = booster
        self.tree_count = booster.best_iteration

    def predict(self, matrix):
        """Probabilities of down, neither and up."""
        return self.booster.predict(matrix, num_iteration=self.tree_count)

    def importance(self):
        """Share of the total gain of each feature, on the training rows."""
        gains = self.booster.feature_importance(importance_type="gain", iteration=self.tree_count)
        return dict(zip(self.names, gains / max(gains.sum(), 1e-12)))


def smallest_leaf_rows(window_count, horizon_seconds, interval_seconds):
    """Rows of the smallest leaf. 50 windows of 60 s = 3,000 decisions = 6,000 rows with the mirror."""
    return window_count * horizon_seconds // interval_seconds * MIRROR_COPIES


def build_parameters(settings, leaf_count, leaf_rows):
    """Parameters of LightGBM. `settings` is the part `boosting` of the config."""
    return {
        "objective": "multiclass", "num_class": CLASS_COUNT, "metric": "multi_logloss",
        "learning_rate": settings["learning_rate"], "num_leaves": leaf_count, "min_data_in_leaf": leaf_rows,
        "feature_fraction": settings["feature_share"], "bagging_fraction": settings["row_share"], "bagging_freq": 1,
        "seed": settings["seed"], "deterministic": True, "force_row_wise": True, "verbosity": -1,
    }


def fit_boosting_models(names, training, validation, settings, horizon_seconds, interval_seconds):
    """Fits one model per setting. training and validation: (matrix, classes). Returns setting -> model.

    The mirror rows are only in the training set.
    """
    rows, classes = add_mirror_rows(names, training[0], training[1])
    models = {}
    for leaf_count in settings["leaf_counts"]:
        for window_count in settings["windows_per_leaf"]:
            leaf_rows = smallest_leaf_rows(window_count, horizon_seconds, interval_seconds)
            parameters = build_parameters(settings, leaf_count, leaf_rows)
            # The bins depend on the smallest leaf, so the data set is built again for each setting.
            training_set = lightgbm.Dataset(rows, classes, feature_name=names, params=parameters)
            validation_set = training_set.create_valid(validation[0], validation[1])
            booster = lightgbm.train(
                parameters, training_set, num_boost_round=settings["most_trees"], valid_sets=[validation_set],
                callbacks=[lightgbm.early_stopping(settings["patience"], verbose=False)],
            )
            name = str(leaf_count) + " leaves, " + str(window_count) + " windows"
            models[name] = BoostingModel(names, booster)
    return models
