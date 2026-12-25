"""Puts the features and the labels of the same decisions together."""

import dataclasses

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.calendars.cme_sessions import NANOSECONDS_PER_SECOND
from src.features.feature_sets import add_barrier_features

# From the future: used to train and to measure, never given to a model.
OUTCOME_COLUMNS = ["label", "exit_ts_ns", "exit_move_ticks", "exit_spread_ticks"]
KNOWN_COLUMNS = ["decision_ts_ns", "mid_ticks", "spread_ticks", "barrier_ticks"]


@dataclasses.dataclass
class DecisionRows:
    """One row per decision. `features` is known at the decision, `outcomes` is not."""

    times_ns: np.ndarray
    features: dict
    outcomes: dict


def keep_training_decisions(times_ns, seconds_between_decisions):
    """True for one decision every N seconds, on round times. Example with 5: 10:00:00, 10:00:05...

    Two decisions 1 second apart have almost the same label: for a training, they only take memory.
    """
    return (np.asarray(times_ns) // NANOSECONDS_PER_SECOND) % seconds_between_decisions == 0


def keep_rows(rows, is_kept):
    """Some of the rows."""
    return DecisionRows(
        times_ns=rows.times_ns[is_kept],
        features={name: values[is_kept] for name, values in rows.features.items()},
        outcomes={name: values[is_kept] for name, values in rows.outcomes.items()},
    )


def load_labels(path, horizon_seconds, barrier_multiple):
    """Labels of one horizon and one barrier width."""
    table = pq.read_table(
        path, columns=KNOWN_COLUMNS + OUTCOME_COLUMNS,
        filters=[("horizon_seconds", "=", horizon_seconds), ("barrier_multiple", "=", barrier_multiple)],
    )
    if table.num_rows == 0:
        raise ValueError("No label for this horizon and this width in " + str(path))
    return {name: table[name].to_numpy() for name in table.column_names}


def load_session_rows(features_path, labels_path, horizon_seconds, barrier_multiple):
    """Rows of one session. A decision without a label is not used."""
    labels = load_labels(labels_path, horizon_seconds, barrier_multiple)
    table = pq.read_table(features_path)
    feature_times = table["decision_ts_ns"].to_numpy()
    rows = np.searchsorted(feature_times, labels["decision_ts_ns"])
    if not np.array_equal(feature_times[rows], labels["decision_ts_ns"]):
        raise ValueError("A decision has no features in " + str(features_path))
    table = table.take(pa.array(rows))
    columns = {name: table[name].to_numpy() for name in table.column_names}
    if not np.array_equal(columns["mid_ticks"], labels["mid_ticks"]):
        raise ValueError("Features and labels do not come from the same book: " + str(features_path))
    return DecisionRows(
        times_ns=labels["decision_ts_ns"],
        features=add_barrier_features(columns, labels["barrier_ticks"]),
        outcomes={name: labels[name] for name in OUTCOME_COLUMNS},
    )
