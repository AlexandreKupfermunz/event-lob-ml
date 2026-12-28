"""Report of phase 9 on several weeks: which model predicts the NQ price, and by how much. No PyTorch here."""

import dataclasses
import datetime

import numpy as np

from src.eda.report_text import build_table, number_text, percent_text
from src.evaluation.blocks import number_blocks, ratio_interval
from src.evaluation.probabilities import auc_scores, mean_log_loss, naive_probabilities, split_log_loss
from src.evaluation.trades import confidence_limit, simulate_trades
from src.features.feature_sets import WITH_LEVELS, WITH_PAST, knows_direction
from src.models.decision_inputs import NEITHER, to_classes
from src.training.decision_rows import keep_rows, keep_training_decisions, load_session_rows
from src.training.price_days import (CHOICE, TEST, TRAINING, is_compared, list_sessions, prediction_path,
                                     read_predictions, session_file)
from src.training.price_reference import LIGHTGBM, LOGISTIC, MODEL_KINDS, name_reference

MESSAGES = "messages"
SUMMARIES = "summaries"
NAIVE = "naive"
SIZE, DIRECTION = 0, 1
ALL = "all"


@dataclasses.dataclass
class Outcomes:
    """What happened after the compared decisions of a role."""

    times: np.ndarray
    sessions: np.ndarray
    classes: np.ndarray
    spreads: np.ndarray
    outcomes: dict


def load_outcomes(config, role, horizon, root):
    """Labels of the compared decisions, in the order of the predictions."""
    parts = []
    names = []
    for session_name in list_sessions(config, role):
        rows = load_session_rows(session_file(config, "features_dir", session_name, root),
                                 session_file(config, "labels_dir", session_name, root), horizon,
                                 config["barrier_multiple"])
        rows = keep_rows(rows, is_compared(config, session_name, rows.times_ns))
        parts.append(rows)
        names.append(np.full(len(rows.times_ns), session_name))
    outcomes = {name: np.concatenate([rows.outcomes[name] for rows in parts]) for name in parts[0].outcomes}
    return Outcomes(np.concatenate([rows.times_ns for rows in parts]), np.concatenate(names),
                    to_classes(outcomes["label"]), np.concatenate([rows.features["spread_ticks"] for rows in parts]),
                    outcomes)


def load_training_classes(config, horizon, root):
    """Classes of the training decisions of the references, for the naive model."""
    classes = []
    for session_name in list_sessions(config, TRAINING):
        rows = load_session_rows(session_file(config, "features_dir", session_name, root),
                                 session_file(config, "labels_dir", session_name, root), horizon,
                                 config["barrier_multiple"])
        kept = keep_training_decisions(rows.times_ns, config["reference"]["seconds_between_training_decisions"])
        classes.append(to_classes(rows.outcomes["label"][kept]))
    return np.concatenate(classes)


def find_week(session_name):
    """Sunday of the week of a session."""
    day = datetime.date.fromisoformat(session_name)
    return (day - datetime.timedelta(days=day.weekday() + 1)).isoformat()


class HorizonResults:
    """Every finished model at one horizon, on exactly the same decisions."""

    def __init__(self, config, horizon, root):
        self.config = config
        self.horizon = horizon
        self.choice = load_outcomes(config, CHOICE, horizon, root)
        self.test = load_outcomes(config, TEST, horizon, root)
        self.weeks = np.array([find_week(name) for name in self.test.sessions])
        self.blocks = number_blocks(self.test.times, config["block_seconds"])
        self.predictions = {}
        self.notes = {}
        for name in list_model_names(config):
            path = prediction_path(config, name, horizon, root)
            if path.exists():
                self._add(name, read_predictions(path))
        naive = naive_probabilities(load_training_classes(config, horizon, root), len(self.test.times))
        self.losses = {NAIVE: np.array(split_log_loss(naive, self.test.classes))}
        for name, saved in self.predictions.items():
            self.losses[name] = np.array(split_log_loss(saved["test"], self.test.classes))

    def _add(self, name, saved):
        """Refuses a model that does not have the same decisions."""
        for role, outcomes in [("choice", self.choice), ("test", self.test)]:
            if not np.array_equal(saved[role + "_times"], outcomes.times):
                raise ValueError("Not the same decisions: " + name)
        self.predictions[name] = saved
        self.notes[name] = str(saved["note"])

    def find_best_reference(self):
        """The reference with the lowest loss on the choice week. The test weeks are not used."""
        losses = {}
        for kind in MODEL_KINDS:
            for version in self.config["reference"]["versions"]:
                name = name_reference(kind, version)
                losses[name] = mean_log_loss(self.predictions[name]["choice"], self.choice.classes)
        return min(losses, key=losses.get)

    def skill(self, better, reference, part=None, week=ALL, session=None):
        """(loss of the reference - loss of the model) / naive loss, with its interval."""
        difference = self.losses[reference] - self.losses[better]
        if part is None:
            gains = difference.sum(axis=0)
        else:
            gains = difference[part]
        chosen = np.ones(len(gains), dtype=bool)
        if week != ALL:
            chosen = self.weeks == week
        if session is not None:
            chosen = self.test.sessions == session
        naive_loss = self.losses[NAIVE].sum(axis=0)
        return ratio_interval(gains[chosen], naive_loss[chosen], self.blocks[chosen], self.config["draw_count"],
                              self.config["draw_seed"])

    def is_success(self, better, reference):
        """The rule of the journal: large enough, interval above 0, and above 0 in each week."""
        value, low, _ = self.skill(better, reference)
        weeks = [self.skill(better, reference, week=week)[0] for week in self.config["test_weeks"]]
        return value >= self.config["smallest_gain"] and low > 0 and min(weeks) > 0


def list_model_names(config):
    """References, then transformers."""
    names = [name_reference(kind, version) for kind in MODEL_KINDS for version in config["reference"]["versions"]]
    return names + [model["name"] for model in config["finetuning"]["models"]]


def interval_text(values):
    """Value and 95% interval, in percent."""
    return "{} [{}, {}]".format(*[percent_text(value, 2) for value in values])


def yes_or_no(is_true):
    """Text of a rule."""
    if is_true:
        return "**yes**"
    return "no"


def list_comparisons(results):
    """(first model, second model, question). The questions that decide."""
    best = results.find_best_reference()
    pairs = []
    for kind in MODEL_KINDS:
        pairs.append((name_reference(kind, WITH_PAST), name_reference(kind, 3), "10 s of past, " + kind))
        pairs.append((name_reference(kind, WITH_LEVELS), name_reference(kind, 3), "10 levels of the book, " + kind))
    pairs.append((MESSAGES, best, "Transformer against the best reference"))
    pairs.append((SUMMARIES, MESSAGES, "Do the summaries help?"))
    pairs.append((SUMMARIES, best, "Transformer with summaries against the best reference"))
    return [pair for pair in pairs if pair[0] in results.predictions and pair[1] in results.predictions]


def model_knows_direction(name):
    """Version 0 has no feature that makes a difference between up and down."""
    for kind in [LOGISTIC, LIGHTGBM]:
        if name.startswith(kind + "_v"):
            return knows_direction(int(name.removeprefix(kind + "_v")))
    return True


def build_skill_table(results):
    """Each model against the naive model."""
    rows = []
    for name, saved in results.predictions.items():
        size_auc, direction_auc = auc_scores(saved["test"], results.test.classes)
        direction_text = "none"
        if model_knows_direction(name):
            direction_text = number_text(direction_auc, 3)
        rows.append([name, interval_text(results.skill(name, NAIVE))]
                    + [percent_text(results.skill(name, NAIVE, week=week)[0], 2)
                       for week in results.config["test_weeks"]]
                    + [interval_text(results.skill(name, NAIVE, SIZE)),
                       interval_text(results.skill(name, NAIVE, DIRECTION)), number_text(size_auc, 3), direction_text])
    return build_table(["Model", "Skill"] + ["Week of " + week for week in results.config["test_weeks"]]
                       + ["Size part", "Direction part", "AUC size", "AUC direction"], rows)


def build_comparison_table(results):
    """The questions, with the rule of success."""
    rows = []
    for better, reference, question in list_comparisons(results):
        rows.append([question + ": " + better + " - " + reference, interval_text(results.skill(better, reference))]
                    + [percent_text(results.skill(better, reference, week=week)[0], 2)
                       for week in results.config["test_weeks"]]
                    + [interval_text(results.skill(better, reference, DIRECTION)),
                       yes_or_no(results.is_success(better, reference))])
    return build_table(["Skill added by the first model", "Both weeks"]
                       + ["Week of " + week for week in results.config["test_weeks"]]
                       + ["Direction part", "Rule reached"], rows)


def simulate_model(results, name, top_share):
    """Trades of the test weeks, one day after the other. Returns (times, gains, costs, number of signals)."""
    saved = results.predictions[name]
    limit = confidence_limit(saved["choice"], top_share)
    parts = []
    for session_name in np.unique(results.test.sessions):
        chosen = results.test.sessions == session_name
        parts.append(simulate_trades(saved["test"][chosen], limit, results.test.times[chosen],
                                     results.test.spreads[chosen],
                                     {key: values[chosen] for key, values in results.test.outcomes.items()},
                                     results.config["commission_ticks"]))
    return (np.concatenate([part.times_ns for part in parts]), np.concatenate([part.gains for part in parts]),
            np.concatenate([part.costs for part in parts]), sum(part.signal_count for part in parts))


def build_trade_table(results, names):
    """Gain after costs of the most confident decisions."""
    config = results.config
    rows = []
    for name in names:
        for top_share in config["top_shares"]:
            times, gains, costs, signal_count = simulate_model(results, name, top_share)
            value, low, high = ratio_interval(gains, np.ones(len(gains)), number_blocks(times, config["block_seconds"]),
                                              config["draw_count"], config["draw_seed"])
            won = np.nan
            cost = np.nan
            if len(gains) > 0:
                won = np.mean(gains > 0)
                cost = np.mean(costs)
            rows.append([name + ", top " + percent_text(top_share, 0),
                         percent_text(signal_count / len(results.test.times)), number_text(len(gains), 0),
                         percent_text(won), number_text(value + cost, 2), number_text(cost, 2), number_text(value, 2),
                         "[" + number_text(low, 2) + ", " + number_text(high, 2) + "]"])
    return build_table(["Model", "Real share of signals", "Trades", "Won", "Before costs", "Cost", "After costs",
                        "95% interval"], rows)


def build_day_table(results, names):
    """Skill of a few models, day by day."""
    rows = []
    for session_name in np.unique(results.test.sessions):
        chosen = results.test.sessions == session_name
        rows.append([str(session_name), percent_text(np.mean(results.test.classes[chosen] == NEITHER))]
                    + [percent_text(results.skill(name, NAIVE, session=session_name)[0], 2) for name in names])
    return build_table(["Day", "Neither"] + names, rows)


def build_horizon_lines(results, title):
    """One horizon."""
    best = results.find_best_reference()
    shown = [name for name in [best, MESSAGES, SUMMARIES] if name in results.predictions]
    lines = ["## {}: {} s, {}, {} blocks, {:,} decisions".format(
        title, results.horizon, "-".join(results.config["window"]), len(np.unique(results.blocks)),
        len(results.test.times)), "",
        "Best reference, chosen on the choice week: **" + best + "**.", "",
        "Skill against the naive model (0 = naive, below 0 = worse).", ""]
    lines += build_skill_table(results)
    lines += ["### Questions", "",
              "Rule: at least {}, interval above 0, and above 0 in each week.".format(
                  percent_text(results.config["smallest_gain"], 0)), ""] + build_comparison_table(results)
    lines += ["### Day by day", ""] + build_day_table(results, shown)
    lines += ["### Trades", "", "One position at a time. Means in ticks. No latency, no slippage.", ""]
    # Without a signed feature, the confidence would be only a rounding noise.
    lines += build_trade_table(results, [name for name in shown if model_knows_direction(name)])
    lines += ["### Settings", ""] + build_table(
        ["Model", "Kept setting (loss of each try on the choice week)"],
        [[name, note] for name, note in results.notes.items()])
    return lines


def build_report(config, results_by_horizon):
    """The whole report. The first horizon is the main test."""
    missing = [name for name in list_model_names(config)
               if any(name not in results.predictions for results in results_by_horizon)]
    lines = [
        "# Phase 9 on 11 weeks: prediction of the price, " + config["market"], "",
        "Written by `scripts/report_price.py`. Do not edit by hand. The rules and the conclusions are in the journal "
        "(2026-12-28).", "",
        "- Training: {} weeks. Settings and stop: week of {}. Test: weeks of {}.".format(
            len(config["training_weeks"]), ", ".join(config["choice_weeks"]), " and ".join(config["test_weeks"])),
        "- References: v0 = time, calendar, spread, barrier. v1 = v0 + last 2048 messages. v3 = v1 + ES. "
        "v5 = v3 + last 10 s. v6 = v3 + 10 levels of the book.",
        "- `messages`: transformer, last 2048 messages. `summaries`: the same, and 40,320 older messages in 240 "
        "summaries.",
        "- Every model is measured on the same decisions, one every {} seconds.".format(
            config["seconds_between_compared_decisions"]),
        "- Intervals: 95%, blocks of {} minutes.".format(config["block_seconds"] // 60), "",
    ]
    if len(missing) > 0:
        lines += ["**Not finished yet: " + ", ".join(missing) + ".**", ""]
    for title, results in zip(["Main test", "Second test"], results_by_horizon):
        lines += build_horizon_lines(results, title)
    return "\n".join(lines).rstrip() + "\n"
