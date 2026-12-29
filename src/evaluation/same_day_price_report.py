"""Report of the same-day test on the price. No PyTorch here."""

import numpy as np

from src.continual.price_plan import (CONTINUOUS, FROZEN, LATE, choose_message_rate, plan_frozen_week,
                                      plan_learning_week, predictions_path, read_version)
from src.eda.report_text import build_table, number_text, percent_text
from src.evaluation.blocks import number_blocks
from src.evaluation.price_report import (DIRECTION, NAIVE, SIZE, HorizonResults, Outcomes, build_day_table,
                                         build_trade_table, find_week, interval_text, load_outcomes,
                                         load_training_classes, yes_or_no)
from src.evaluation.probabilities import auc_scores, naive_probabilities, split_log_loss
from src.evaluation.recalibration import recalibrate_week
from src.training.price_days import CHOICE, TEST, prediction_path, read_predictions

RECALIBRATED = "recalibrated"
REFERENCE_FILE = "logistic_v5"                 # best reference of phase 9 at the two horizons
VERSIONS = [FROZEN, RECALIBRATED, LATE, CONTINUOUS]
COMPARISONS = [(CONTINUOUS, FROZEN, "1. Does learning during the week help?"),
               (CONTINUOUS, LATE, "2. Does the same day help more than 24 hours before?"),
               (CONTINUOUS, RECALIBRATED, "3. Is it more than a correction of the level of the volatility?"),
               (RECALIBRATED, FROZEN, "Does the simple correction help?"),
               (LATE, FROZEN, "Does learning 24 hours late help?"),
               (CONTINUOUS, REFERENCE_FILE, "Against the best reference, which does not learn")]
DECIDING_COUNT = 3


def read_week(config, price_config, rate, sunday, place, root):
    """{version: (times, probabilities)} of one week at one horizon, Tuesday to Friday."""
    horizon = price_config["horizons"][place]
    frozen = read_version(config, plan_frozen_week(config, price_config["window"], sunday).name, FROZEN, root)
    probabilities = frozen["probabilities"][:, place]
    found = {FROZEN: (frozen["times"], probabilities),
             RECALIBRATED: (frozen["times"], recalibrate_week(frozen["times"], probabilities,
                                                              frozen["classes"][:, place], horizon,
                                                              config["slot_minutes"] * 60))}
    name = plan_learning_week(config, price_config["window"], rate, sunday).name
    for version in [LATE, CONTINUOUS]:
        saved = read_version(config, name, version, root)
        found[version] = (saved["times"], saved["probabilities"][:, place])
    return found


def keep_times(outcomes, times):
    """The outcomes of some decisions."""
    chosen = np.isin(outcomes.times, times)
    if chosen.sum() != len(times):
        raise ValueError("A decision has no outcome")
    return Outcomes(outcomes.times[chosen], outcomes.sessions[chosen], outcomes.classes[chosen],
                    outcomes.spreads[chosen], {name: values[chosen] for name, values in outcomes.outcomes.items()})


def take_times(found, times):
    """Probabilities of exactly these decisions."""
    known_times, probabilities = found
    places = np.minimum(np.searchsorted(known_times, times), len(known_times) - 1)
    if not np.array_equal(known_times[places], times):
        raise ValueError("A version does not have all the decisions")
    return probabilities[places]


class SameDayResults(HorizonResults):
    """Every version at one horizon, on the same decisions of Tuesday to Friday."""

    def __init__(self, config, price_config, rate, place, root):
        self.config = dict(price_config, test_weeks=config["test_weeks"])
        self.horizon = price_config["horizons"][place]
        choice = read_week(config, price_config, rate, config["settings_week"], place, root)
        weeks = [read_week(config, price_config, rate, sunday, place, root) for sunday in config["test_weeks"]]
        test = {version: tuple(np.concatenate([week[version][part] for week in weeks]) for part in [0, 1])
                for version in VERSIONS}
        # `continuous` has no Monday: its decisions are those of the comparison.
        self.choice = keep_times(load_outcomes(price_config, CHOICE, self.horizon, root), choice[CONTINUOUS][0])
        self.test = keep_times(load_outcomes(price_config, TEST, self.horizon, root), test[CONTINUOUS][0])
        self.weeks = np.array([find_week(name) for name in self.test.sessions])
        self.blocks = number_blocks(self.test.times, price_config["block_seconds"])
        self.predictions = {version: {"choice": take_times(choice[version], self.choice.times),
                                      "test": take_times(test[version], self.test.times)} for version in VERSIONS}
        reference = read_predictions(prediction_path(price_config, REFERENCE_FILE, self.horizon, root))
        self.predictions[REFERENCE_FILE] = {
            role: take_times((reference[role + "_times"], reference[role]), outcomes.times)
            for role, outcomes in [(CHOICE, self.choice), (TEST, self.test)]}
        naive = naive_probabilities(load_training_classes(price_config, self.horizon, root), len(self.test.times))
        self.losses = {NAIVE: np.array(split_log_loss(naive, self.test.classes))}
        for name, saved in self.predictions.items():
            self.losses[name] = np.array(split_log_loss(saved["test"], self.test.classes))


def build_skill_table(results):
    """Each version against the naive model."""
    rows = []
    for name, saved in results.predictions.items():
        size_auc, direction_auc = auc_scores(saved["test"], results.test.classes)
        rows.append([name, interval_text(results.skill(name, NAIVE))]
                    + [percent_text(results.skill(name, NAIVE, week=week)[0], 2)
                       for week in results.config["test_weeks"]]
                    + [interval_text(results.skill(name, NAIVE, SIZE)),
                       interval_text(results.skill(name, NAIVE, DIRECTION)), number_text(size_auc, 3),
                       number_text(direction_auc, 3)])
    return build_table(["Version", "Skill"] + ["Week of " + week for week in results.config["test_weeks"]]
                       + ["Size part", "Direction part", "AUC size", "AUC direction"], rows)


def build_question_table(results):
    """The differences. Only the first ones have the rule of success."""
    rows = []
    for number, (better, other, question) in enumerate(COMPARISONS):
        rule = "no rule"
        if number < DECIDING_COUNT:
            rule = yes_or_no(results.is_success(better, other))
        rows.append([question + " " + better + " - " + other, interval_text(results.skill(better, other))]
                    + [percent_text(results.skill(better, other, week=week)[0], 2)
                       for week in results.config["test_weeks"]]
                    + [interval_text(results.skill(better, other, DIRECTION)), rule])
    return build_table(["Skill added by the first version", "Both weeks"]
                       + ["Week of " + week for week in results.config["test_weeks"]]
                       + ["Direction part", "Rule reached"], rows)


def build_horizon_lines(results, title):
    """One horizon."""
    lines = ["## {}: {} s, {}, {} blocks, {:,} decisions".format(
        title, results.horizon, "-".join(results.config["window"]), len(np.unique(results.blocks)),
        len(results.test.times)), "", "Skill against the naive model (0 = naive).", ""]
    lines += build_skill_table(results)
    lines += ["### Questions", "", "Rule: at least {}, interval above 0, and above 0 in each week.".format(
        percent_text(results.config["smallest_gain"], 0)), ""] + build_question_table(results)
    lines += ["### Day by day", ""] + build_day_table(results, list(results.predictions))
    lines += ["### Trades", "", "One position at a time. Means in ticks. No latency, no slippage.", ""]
    return lines + build_trade_table(results, [FROZEN, LATE, CONTINUOUS])


def build_report(config, price_config, root):
    """The whole report, from the saved predictions."""
    rate, losses = choose_message_rate(config, price_config["window"], root)
    lines = [
        "# Same-day learning on the price, " + price_config["market"], "",
        "Written by `scripts/report_same_day_price.py`. Do not edit by hand. The rules are in the journal "
        "(2026-12-29).", "",
        "- Model: transformer with summaries, fine-tuned in phase 9 (weights kept at {} s, used for the two horizons)."
        .format(config["start_horizon"]),
        "- `frozen`: never changed. `continuous`: learns every {} min, and keeps the days before. `late`: the same, "
        "24 hours late. `recalibrated`: frozen, with the size corrected by two numbers.".format(
            config["slot_minutes"]),
        "- Test: Tuesday to Friday of the weeks of " + " and ".join(config["test_weeks"]) + ".",
        "- The learning is supposed to take no time.", "",
        "## Message rate, chosen on the week of " + config["settings_week"], "",
        "Loss of `continuous` at {} s. 0 = it learns the prices only.".format(price_config["horizons"][0]), "",
    ]
    rows = []
    for tried, loss in losses.items():
        mark = ""
        if tried == rate:
            mark = "**kept**"
        rows.append([str(tried), number_text(loss, 4), mark])
    lines += build_table(["Message rate", "Loss", ""], rows)
    for place, title in enumerate(["Main test", "Second test"]):
        lines += build_horizon_lines(SameDayResults(config, price_config, rate, place, root), title)
    return "\n".join(lines).rstrip() + "\n"


def list_missing_runs(config, price_config, root):
    """Names of the runs without predictions."""
    window = price_config["window"]
    names = [plan_learning_week(config, window, rate, config["settings_week"]).name
             for rate in config["message_learning_rates"]]
    names += [plan_frozen_week(config, window, week).name for week in [config["settings_week"]] + config["test_weeks"]]
    missing = [name for name in names if not predictions_path(config, name, root).exists()]
    if len(missing) > 0:
        return missing
    rate, _ = choose_message_rate(config, window, root)
    names = [plan_learning_week(config, window, rate, week).name for week in config["test_weeks"]]
    return [name for name in names if not predictions_path(config, name, root).exists()]
