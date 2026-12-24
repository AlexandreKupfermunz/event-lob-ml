"""Report of a baseline model: skill, comparisons of the versions, trades after costs."""

import numpy as np

from src.eda.report_text import build_table, number_text, percent_text
from src.evaluation.blocks import number_blocks, ratio_interval
from src.evaluation.probabilities import auc_scores, split_log_loss
from src.evaluation.trades import confidence_limit, simulate_trades
from src.features.feature_sets import knows_direction
from src.models.decision_inputs import to_classes
from src.training.baseline_run import rows_in_window

ALL_ROUNDS = "Both"
REFERENCE = "reference "          # + version: the same version of the reference model
SHOWN_FEATURES = 10


class DayLosses:
    """Log losses of the test decisions of one part of the day, for all the rounds."""

    def __init__(self, config, test_config, results, references):
        self.versions = config["versions"]
        self.rounds = []
        self.times = []
        self.classes = []
        self.losses = {name: [] for name in ["naive"] + self.versions}
        if len(references) > 0:
            for version in self.versions:
                self.losses[REFERENCE + str(version)] = []
        self.probabilities = {version: [] for version in self.versions}
        for round_config in config["rounds"]:
            result = results[(round_config["name"], test_config["horizon_seconds"])]
            chosen = rows_in_window(result.test.times_ns, round_config["test"], test_config["window"])
            classes = to_classes(result.test.outcomes["label"])[chosen]
            self.rounds.append(np.full(len(classes), round_config["name"]))
            self.times.append(result.test.times_ns[chosen])
            self.classes.append(classes)
            self.losses["naive"].append(np.array(split_log_loss(result.naive[chosen], classes)))
            for version in self.versions:
                probabilities = result.test_probabilities[version][chosen]
                self.probabilities[version].append(probabilities)
                self.losses[version].append(np.array(split_log_loss(probabilities, classes)))
                if len(references) > 0:
                    other = references[(round_config["name"], test_config["horizon_seconds"])][version][chosen]
                    self.losses[REFERENCE + str(version)].append(np.array(split_log_loss(other, classes)))
        self.rounds = np.concatenate(self.rounds)
        self.blocks = number_blocks(np.concatenate(self.times), config["block_seconds"])
        for name in self.losses:
            self.losses[name] = np.concatenate(self.losses[name], axis=1)

    def skill(self, better, reference, part, round_name, config):
        """(loss of the reference - loss of the model) / naive loss. part: 0 size, 1 direction, None both."""
        if round_name == ALL_ROUNDS:
            chosen = np.ones(len(self.rounds), dtype=bool)
        else:
            chosen = self.rounds == round_name
        difference = self.losses[reference] - self.losses[better]
        if part is None:
            gains = np.sum(difference, axis=0)
        else:
            gains = difference[part]
        naive_loss = np.sum(self.losses["naive"], axis=0)
        return ratio_interval(gains[chosen], naive_loss[chosen], self.blocks[chosen],
                              config["draw_count"], config["seed"])


def interval_text(values, decimals=2):
    """Value and 95% interval, in percent."""
    value, low, high = values
    return (percent_text(value, decimals) + " [" + percent_text(low, decimals) + ", "
            + percent_text(high, decimals) + "]")


def build_skill_lines(config, losses):
    """Each version against the naive model."""
    rows = []
    round_names = [round_config["name"] for round_config in config["rounds"]]
    for version in config["versions"]:
        row = [str(version)]
        for name in round_names:
            row.append(percent_text(losses.skill(version, "naive", None, name, config)[0], 2))
        row.append(interval_text(losses.skill(version, "naive", None, ALL_ROUNDS, config)))
        row.append(interval_text(losses.skill(version, "naive", 0, ALL_ROUNDS, config)))
        row.append(interval_text(losses.skill(version, "naive", 1, ALL_ROUNDS, config)))
        for place in [0, 1]:
            scores = [auc_scores(probabilities, classes)[place]
                      for probabilities, classes in zip(losses.probabilities[version], losses.classes)]
            if place == 1 and not knows_direction(version):
                row.append("none")
            else:
                row.append(" / ".join(number_text(score, 3) for score in scores))
        rows.append(row)
    headers = ["Version"] + ["Round " + name for name in round_names]
    headers += ["Both rounds", "Size part", "Direction part", "AUC size", "AUC direction"]
    return ["Skill against the naive model (0 = naive, below 0 = worse).", ""] + build_table(headers, rows)


def build_comparison_lines(config, losses):
    """One version against another one."""
    rows = []
    for better, reference in config["comparisons"]:
        rows.append([
            str(better) + " against " + str(reference),
            interval_text(losses.skill(better, reference, None, ALL_ROUNDS, config)),
            interval_text(losses.skill(better, reference, 0, ALL_ROUNDS, config)),
            interval_text(losses.skill(better, reference, 1, ALL_ROUNDS, config)),
        ])
    return ["Skill added by the first version. An interval that contains 0 proves nothing.", ""] + build_table(
        ["Versions", "Both rounds", "Size part", "Direction part"], rows)


def build_reference_lines(config, losses):
    """Each version against the same version of the reference model."""
    rows = []
    for version in config["versions"]:
        reference = REFERENCE + str(version)
        rows.append([str(version)] + [
            interval_text(losses.skill(version, reference, part, ALL_ROUNDS, config)) for part in [None, 0, 1]])
    return ["Skill added by " + config["model"] + ", against the " + config["reference_model"]
            + " regression with the same features.", ""] + build_table(
        ["Version", "Both rounds", "Size part", "Direction part"], rows)


def build_importance_lines(config, results):
    """The features that the trees use the most. Measured on the training rows: it is not a proof."""
    version = max(config["versions"])
    lines = ["## Most used features, version " + str(version), "",
             "Share of the total gain of the trees. One column per round and horizon.", ""]
    columns = {}
    for (round_name, horizon), result in results.items():
        columns["Round " + round_name + ", " + str(horizon) + " s"] = result.models[version].importance()
    means = {}
    for name in next(iter(columns.values())):
        means[name] = np.mean([shares[name] for shares in columns.values()])
    rows = []
    for name in sorted(means, key=means.get, reverse=True)[:SHOWN_FEATURES]:
        rows.append([name] + [percent_text(shares[name]) for shares in columns.values()])
    return lines + build_table(["Feature"] + list(columns), rows)


def collect_trades(config, test_config, results, version, top_share):
    """Trades of all the rounds: (times, gains, costs, number of signals, number of decisions)."""
    times = []
    gains = []
    costs = []
    signal_count = 0
    decision_count = 0
    for round_config in config["rounds"]:
        result = results[(round_config["name"], test_config["horizon_seconds"])]
        on_validation = rows_in_window(result.validation.times_ns, round_config["validation"], test_config["window"])
        limit = confidence_limit(result.validation_probabilities[version][on_validation], top_share)
        on_test = rows_in_window(result.test.times_ns, round_config["test"], test_config["window"])
        outcomes = {name: values[on_test] for name, values in result.test.outcomes.items()}
        trades = simulate_trades(
            result.test_probabilities[version][on_test], limit, result.test.times_ns[on_test],
            result.test.features["spread_ticks"][on_test], outcomes, config["commission_ticks"])
        times.append(trades.times_ns)
        gains.append(trades.gains)
        costs.append(trades.costs)
        signal_count += trades.signal_count
        decision_count += int(np.count_nonzero(on_test))
    return np.concatenate(times), np.concatenate(gains), np.concatenate(costs), signal_count, decision_count


def build_trade_lines(config, test_config, results, versions):
    """Gain after costs of the most confident decisions. versions: only those that know a direction."""
    rows = []
    for version in versions:
        for top_share in config["top_shares"]:
            times, gains, costs, signal_count, decision_count = collect_trades(
                config, test_config, results, version, top_share)
            value, low, high = ratio_interval(gains, np.ones(len(gains)), number_blocks(times, config["block_seconds"]),
                                              config["draw_count"], config["seed"])
            won = np.nan
            mean_cost = np.nan
            if len(gains) > 0:
                won = np.mean(gains > 0)
                mean_cost = np.mean(costs)
            rows.append([
                str(version) + ", top " + percent_text(top_share, 0), percent_text(signal_count / decision_count),
                number_text(len(gains), 0), percent_text(won),
                number_text(value + mean_cost, 2), number_text(mean_cost, 2), number_text(value, 2),
                "[" + number_text(low, 2) + ", " + number_text(high, 2) + "]",
            ])
    return build_table(
        ["Version", "Real share of signals", "Trades", "Won", "Before costs", "Cost", "After costs", "95% interval"], rows)


def build_choice_lines(config, results):
    """Settings chosen on the validation day."""
    rows = []
    for (round_name, horizon), result in results.items():
        for version in config["versions"]:
            losses = result.validation_losses[version]
            texts = [str(setting) + ": " + number_text(loss, 4) for setting, loss in losses.items()]
            chosen = str(result.choices[version])
            if config["model"] == "lightgbm":
                chosen += ", " + str(result.models[version].tree_count) + " trees"
            rows.append(["Round " + round_name + ", " + str(horizon) + " s, version " + str(version),
                         chosen, "; ".join(texts)])
    return ["## Settings chosen on the validation day", ""] + build_table(["", "Chosen", "Log loss of each try"], rows)


def build_report(config, results, references):
    """The whole report, in Markdown. references: (round, horizon) -> version -> probabilities, or empty."""
    lines = [
        "# Phase 6: " + config["model"] + " baseline, " + config["market"], "",
        "Written by `scripts/run_baseline.py`. Do not edit by hand. The conclusions are in `reports/JOURNAL.md`.", "",
        "Versions: 0 = time, calendar, spread, barrier. 1 = 0 + last 2048 messages. 2 = 1 + slow past. "
        "3 = 1 + other market. 4 = 2 + 3 + slow past of the other market.",
        "Test days: " + ", ".join(round_config["test"] for round_config in config["rounds"])
        + ". One week tests the pipeline, it proves nothing about the market.",
        "Intervals: 95%, blocks of " + str(config["block_seconds"] // 60) + " minutes.", "",
    ]
    for test_config in config["tests"]:
        losses = DayLosses(config, test_config, results, references)
        lines += ["## " + test_config["name"] + ": " + str(test_config["horizon_seconds"]) + " s, "
                  + "-".join(test_config["window"]) + ", " + str(len(np.unique(losses.blocks))) + " blocks", ""]
        lines += build_skill_lines(config, losses)
        lines += build_comparison_lines(config, losses)
        if len(references) > 0:
            lines += build_reference_lines(config, losses)
        lines += ["Trades of the two test days, one position at a time. Means in ticks. No latency. "
                  "Version 0 has no trade: nothing in it makes a difference between up and down.", ""]
        # Without a signed feature, P(up) = P(down): the confidence would be only a rounding noise.
        versions = [version for version in config["versions"] if knows_direction(version)]
        lines += build_trade_lines(config, test_config, results, versions)
    if config["model"] == "lightgbm":
        lines += build_importance_lines(config, results)
    lines += build_choice_lines(config, results)
    return "\n".join(lines).rstrip() + "\n"
