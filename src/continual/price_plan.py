"""What the same-day test on the price learns and measures, in order. No PyTorch and no scikit-learn here.

One single training per week gives two versions. Example, Wednesday 10:00:
- continuous: the model has learned everything of the week until Wednesday 10:00;
- late: the same model 24 hours before. It has learned everything until Tuesday 10:00.
So the only difference is the freshness of what was learned. The two predict Wednesday 10:00 to 10:30.
"""

import dataclasses
import datetime

import numpy as np

from src.calendars.weeks import list_week_sessions
from src.continual.same_day_plan import Learn, Measure, count_slots, find_slot

FROZEN = "frozen"
CONTINUOUS = "continuous"
LATE = "late"
SMALLEST_PROBABILITY = 1e-12


@dataclasses.dataclass(frozen=True)
class WeekPlan:
    """One run on one week. message_rate None = nothing is learned."""

    name: str
    message_rate: object
    actions: tuple


def list_days(sunday_text):
    """Monday to Friday."""
    return list_week_sessions(datetime.date.fromisoformat(sunday_text))


def list_window_slots(config, window):
    """Slots of the measured part of the day."""
    return list(range(find_slot(window[0], config["slot_minutes"]), find_slot(window[1], config["slot_minutes"])))


def plan_frozen_week(config, window, sunday_text):
    """The model of phase 9, never changed. Monday is measured too: the recalibration learns from it."""
    actions = [Measure(FROZEN, day, slot) for day in list_days(sunday_text)
               for slot in list_window_slots(config, window)]
    return WeekPlan(FROZEN + "_" + sunday_text, None, tuple(actions))


def plan_learning_week(config, window, message_rate, sunday_text):
    """Learns the week slot by slot. Each state is measured on the next slot of today and of tomorrow."""
    days = list_days(sunday_text)
    measured_slots = list_window_slots(config, window)
    actions = []
    for number, day in enumerate(days):
        is_last_day = number == len(days) - 1
        slot_count = count_slots(day, config["slot_minutes"])
        if is_last_day:
            slot_count = measured_slots[-1] + 1
        for slot in range(slot_count):
            if slot in measured_slots:
                if number > 0:
                    actions.append(Measure(CONTINUOUS, day, slot))
                if not is_last_day:
                    actions.append(Measure(LATE, days[number + 1], slot))
            if not is_last_day or slot != measured_slots[-1]:
                actions.append(Learn(day, slot))
    return WeekPlan("continuous_rate{}_{}".format(message_rate, sunday_text), message_rate, tuple(actions))


def list_known_decisions(times_ns, start_ns, end_ns, longest_horizon_seconds, spacing_seconds):
    """Decisions that can be learned at the end of a slot, because their answers are known then.

    Example: slot 10:00-10:30, longest horizon 60 s. The decision of 10:29:30 is known at 10:30:30: too late.
    So this slot gives the decisions after 9:59:00 and until 10:29:00.
    """
    delay = longest_horizon_seconds * 1_000_000_000
    is_known = (times_ns > start_ns - delay) & (times_ns <= end_ns - delay)
    return np.flatnonzero(is_known & ((times_ns // 1_000_000_000) % spacing_seconds == 0))


def mean_loss(probabilities, classes):
    """Mean log loss of the 3 classes."""
    chosen = probabilities[np.arange(len(classes)), classes]
    return float(-np.log(np.maximum(chosen, SMALLEST_PROBABILITY)).mean())


def predictions_path(config, name, root):
    """File of the predictions of a run."""
    return root / config["predictions_dir"] / (name + ".npz")


def read_version(config, name, version, root):
    """Predictions of one version: times, classes [decision, horizon], probabilities [decision, horizon, class]."""
    with np.load(predictions_path(config, name, root)) as saved:
        chosen = saved["versions"] == version
        order = np.argsort(saved["times"][chosen], kind="stable")
        return {field: saved[field][chosen][order] for field in ["times", "classes", "probabilities"]}


def choose_message_rate(config, window, root):
    """The rate with the lowest loss of `continuous` at the first horizon, on the settings week.

    Returns (rate, {rate: loss}). No other week is used.
    """
    losses = {}
    for rate in config["message_learning_rates"]:
        name = plan_learning_week(config, window, rate, config["settings_week"]).name
        saved = read_version(config, name, CONTINUOUS, root)
        losses[rate] = mean_loss(saved["probabilities"][:, 0], saved["classes"][:, 0])
    return min(losses, key=losses.get), losses
