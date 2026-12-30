"""Report of the price steps against the direct answer. No PyTorch here.

Every model is shown twice: as it is, and with its size corrected by two numbers (recalibration.py).
The rule of success compares the corrected ones.
"""

import numpy as np

from src.eda.report_text import build_table, number_text, percent_text
from src.evaluation.blocks import number_blocks
from src.evaluation.price_report import (DIRECTION, NAIVE, SIZE, HorizonResults, build_day_table, build_trade_table,
                                         find_week, interval_text, load_outcomes, load_training_classes, yes_or_no)
from src.evaluation.probabilities import auc_scores, naive_probabilities, split_log_loss
from src.evaluation.recalibration import recalibrate_week
from src.training.price_days import CHOICE, TEST, prediction_path, read_predictions

STEPS = "steps"
CORRECTED = " corrected"


def list_comparisons(config):
    """(first model, second model, question). Only the first one has the rule."""
    direct = config["direct_model"]
    reference = config["reference"]
    return [(STEPS + CORRECTED, direct + CORRECTED, "Are the steps better than the direct answer?"),
            (STEPS, direct, "The same, without the correction"),
            (STEPS + CORRECTED, reference + CORRECTED, "Steps against the best reference"),
            (direct + CORRECTED, reference + CORRECTED, "Direct answer against the best reference")]


def correct_weeks(outcomes, probabilities, horizon, slot_seconds):
    """Corrects each week with its own past decisions."""
    weeks = np.array([find_week(name) for name in outcomes.sessions])
    result = np.empty_like(probabilities)
    for week in np.unique(weeks):
        chosen = weeks == week
        result[chosen] = recalibrate_week(outcomes.times[chosen], probabilities[chosen], outcomes.classes[chosen],
                                          horizon, slot_seconds)
    return result


class StepResults(HorizonResults):
    """The three models at one horizon, on the decisions of phase 9."""

    def __init__(self, config, price_config, horizon, root):
        self.config = config
        self.horizon = horizon
        self.choice = load_outcomes(config, CHOICE, horizon, root)
        self.test = load_outcomes(config, TEST, horizon, root)
        self.weeks = np.array([find_week(name) for name in self.test.sessions])
        self.blocks = number_blocks(self.test.times, config["block_seconds"])
        self.predictions = {}
        self.notes = {}
        for name in [config["reference"], config["direct_model"]]:
            self._add(name, read_predictions(prediction_path(price_config, name, horizon, root)))
        self._add(STEPS, read_predictions(prediction_path(config, STEPS, horizon, root)))
        slot_seconds = config["slot_minutes"] * 60
        for name in list(self.predictions):
            saved = self.predictions[name]
            self.predictions[name + CORRECTED] = {
                CHOICE: correct_weeks(self.choice, saved[CHOICE].astype(np.float64), horizon, slot_seconds),
                TEST: correct_weeks(self.test, saved[TEST].astype(np.float64), horizon, slot_seconds)}
        naive = naive_probabilities(load_training_classes(price_config, horizon, root), len(self.test.times))
        self.losses = {NAIVE: np.array(split_log_loss(naive, self.test.classes))}
        for name, saved in self.predictions.items():
            self.losses[name] = np.array(split_log_loss(saved[TEST], self.test.classes))


def build_skill_table(results):
    """Each model against the naive model."""
    rows = []
    for name, saved in results.predictions.items():
        size_auc, direction_auc = auc_scores(saved[TEST], results.test.classes)
        rows.append([name, interval_text(results.skill(name, NAIVE))]
                    + [percent_text(results.skill(name, NAIVE, week=week)[0], 2)
                       for week in results.config["test_weeks"]]
                    + [interval_text(results.skill(name, NAIVE, SIZE)),
                       interval_text(results.skill(name, NAIVE, DIRECTION)), number_text(size_auc, 3),
                       number_text(direction_auc, 3)])
    return build_table(["Model", "Skill"] + ["Week of " + week for week in results.config["test_weeks"]]
                       + ["Size part", "Direction part", "AUC size", "AUC direction"], rows)


def build_question_table(results):
    """The differences."""
    rows = []
    for number, (better, other, question) in enumerate(list_comparisons(results.config)):
        rule = "no rule"
        if number == 0:
            rule = yes_or_no(results.is_success(better, other))
        rows.append([question, interval_text(results.skill(better, other))]
                    + [percent_text(results.skill(better, other, week=week)[0], 2)
                       for week in results.config["test_weeks"]]
                    + [interval_text(results.skill(better, other, DIRECTION)), rule])
    return build_table(["Skill added by the first model", "Both weeks"]
                       + ["Week of " + week for week in results.config["test_weeks"]]
                       + ["Direction part", "Rule reached"], rows)


def build_horizon_lines(results, title):
    """One horizon."""
    corrected = [name for name in results.predictions if name.endswith(CORRECTED)]
    lines = ["## {}: {} s, {}, {} blocks, {:,} decisions".format(
        title, results.horizon, "-".join(results.config["window"]), len(np.unique(results.blocks)),
        len(results.test.times)), "", "Skill against the naive model (0 = naive).", ""]
    lines += build_skill_table(results)
    lines += ["### Questions", "", "Rule: at least {}, interval above 0, and above 0 in each week.".format(
        percent_text(results.config["smallest_gain"], 0)), ""] + build_question_table(results)
    lines += ["### Day by day", ""] + build_day_table(results, corrected)
    lines += ["### Trades", "", "One position at a time. Means in ticks. No latency, no slippage.", ""]
    lines += build_trade_table(results, corrected)
    return lines + ["Weights of `steps`: " + results.notes[STEPS] + ".", ""]


def build_report(config, price_config, root):
    """The whole report. The first horizon is the main test."""
    lines = [
        "# Price steps against the direct answer, " + config["market"], "",
        "Written by `scripts/report_price_steps.py`. Do not edit by hand. The rules are in the journal (2026-12-29).",
        "",
        "- `{}`: transformer with summaries of phase 9, answers up, down or neither.".format(config["direct_model"]),
        "- `steps`: the same transformer and the same training, but it writes the future step by step. {:,} futures "
        "per decision.".format(config["writer"]["futures"]),
        "- `corrected`: the size is corrected by two numbers, from the decisions of the same week that are over.",
        "- Test: weeks of " + " and ".join(config["test_weeks"]) + ", already used several times for the price. "
        "A success is provisional until the final test.", "",
    ]
    for title, horizon in zip(["Main test", "Second test"], config["horizons"]):
        lines += build_horizon_lines(StepResults(config, price_config, horizon, root), title)
    return "\n".join(lines).rstrip() + "\n"
