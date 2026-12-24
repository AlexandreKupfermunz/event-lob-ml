"""Report of phase 9: does the state vector of the transformer help to predict NQ?"""

import numpy as np

from src.eda.report_text import build_table, number_text, percent_text
from src.evaluation.baseline_report import ALL_ROUNDS, DayLosses, build_trade_lines, interval_text
from src.evaluation.probabilities import auc_scores


def list_names(config):
    """Names of all the models of the report: phase 6 first, then phase 9."""
    return [model["name"] for model in config["saved_models"]] + [model["name"] for model in config["models"]]


def build_losses(config, test_config, results, names):
    """Losses of these models on one test."""
    return DayLosses({**config, "versions": names}, test_config, results, {})


def build_skill_lines(config, losses):
    """Each model against the naive model."""
    round_names = [round_config["name"] for round_config in config["rounds"]]
    rows = []
    for name in losses.versions:
        row = [name]
        for round_name in round_names:
            row.append(percent_text(losses.skill(name, "naive", None, round_name, config)[0], 2))
        for part in [None, 0, 1]:
            row.append(interval_text(losses.skill(name, "naive", part, ALL_ROUNDS, config)))
        for place in [0, 1]:
            if place == 1 and name in config["models_without_direction"]:
                row.append("none")
            else:
                scores = [auc_scores(probabilities, classes)[place]
                          for probabilities, classes in zip(losses.probabilities[name], losses.classes)]
                row.append(" / ".join(number_text(score, 3) for score in scores))
        rows.append(row)
    headers = ["Model"] + ["Round " + name for name in round_names]
    headers += ["Both rounds", "Size part", "Direction part", "AUC size", "AUC direction"]
    return ["Skill against the naive model (0 = naive, below 0 = worse).", ""] + build_table(headers, rows)


def reaches_rule(difference, round_differences, smallest_gain):
    """The success rule of the journal. difference: (value, low, high)."""
    value, low, _ = difference
    return value >= smallest_gain and low > 0 and min(round_differences) > 0


def build_comparison_lines(config, losses, comparisons):
    """First model against the second one, with the success rule."""
    round_names = [round_config["name"] for round_config in config["rounds"]]
    rows = []
    for better, reference in comparisons:
        difference = losses.skill(better, reference, None, ALL_ROUNDS, config)
        by_round = [losses.skill(better, reference, None, name, config)[0] for name in round_names]
        verdict = "not proven"
        if reaches_rule(difference, by_round, config["smallest_gain"]):
            verdict = "**rule reached**"
        rows.append([better + " against " + reference] + [percent_text(value, 2) for value in by_round]
                    + [interval_text(difference), interval_text(losses.skill(better, reference, 0, ALL_ROUNDS, config)),
                       interval_text(losses.skill(better, reference, 1, ALL_ROUNDS, config)), verdict])
    headers = ["Models"] + ["Round " + name for name in round_names]
    headers += ["Both rounds", "Size part", "Direction part", "Rule"]
    return ["Skill added by the first model. Rule: at least " + percent_text(config["smallest_gain"], 0)
            + ", interval above 0, and positive in each round.", ""] + build_table(headers, rows)


def build_choice_lines(results, names):
    """Penalties chosen on the validation day."""
    rows = []
    for (round_name, horizon), result in results.items():
        for name in names:
            texts = [str(penalty) + ": " + number_text(loss, 4)
                     for penalty, loss in result.validation_losses[name].items()]
            rows.append(["Round " + round_name + ", " + str(horizon) + " s, " + name, str(result.choices[name]),
                         "; ".join(texts)])
    return build_table(["", "Chosen", "Log loss of each penalty on the validation day"], rows)


def build_placebo_lines(config, placebo_results):
    """The same measures when nothing can be learned."""
    placebo = config["placebo"]
    names = [model["name"] for model in placebo["models"]]
    test_config = {"horizon_seconds": placebo["horizon_seconds"], "window": placebo["window"]}
    losses = build_losses(config, test_config, placebo_results, names)
    lines = ["## Placebo: " + str(placebo["horizon_seconds"]) + " s, " + "-".join(placebo["window"]), "",
             "The labels of the training and validation days are moved by " + str(placebo["moved_seconds"] // 3600)
             + " hours, so there is no true link to learn. The test labels stay true. A difference seen here is noise: "
             "it says how large a false gain can be.", ""]
    lines += build_skill_lines(config, losses)
    return lines + build_comparison_lines(config, losses, placebo["comparisons"])


def build_report(config, results, placebo_results):
    """The whole report, in Markdown."""
    names = list_names(config)
    new_names = [model["name"] for model in config["models"]]
    lines = [
        "# Phase 9: probing of the frozen transformer, " + config["market"], "",
        "Written by `scripts/run_probing.py`. Do not edit by hand. The rules and the conclusions are in "
        "`reports/JOURNAL.md`.", "",
        "- P0, V1, V3: logistic regressions of phase 6, versions 0, 1 and 3. LightGBM V4: LightGBM of phase 6, version 4.",
        "- P1 = P0 + state vector. P2 = V3 + state vector. Control = P0 + vector of a transformer never trained.",
        "- Test days: " + ", ".join(round_config["test"] for round_config in config["rounds"])
        + ". One week tests the method, it proves nothing about the market.",
        "- Intervals: 95%, blocks of " + str(config["block_seconds"] // 60) + " minutes.", "",
    ]
    for test_config in config["tests"]:
        losses = build_losses(config, test_config, results, names)
        lines += ["## " + test_config["name"] + ": " + str(test_config["horizon_seconds"]) + " s, "
                  + "-".join(test_config["window"]) + ", " + str(len(np.unique(losses.blocks))) + " blocks", ""]
        lines += build_skill_lines(config, losses)
        lines += ["### Comparisons that decide", ""]
        lines += build_comparison_lines(config, losses, test_config["comparisons"])
        lines += ["### Secondary questions", ""]
        lines += build_comparison_lines(config, losses, config["secondary_comparisons"])
        lines += ["### Trades", "", "The two test days, one position at a time. Means in ticks. No latency.", ""]
        lines += build_trade_lines(config, test_config, results, new_names)
    lines += build_placebo_lines(config, placebo_results)
    lines += ["## Penalties", ""] + build_choice_lines(results, new_names)
    lines += ["Placebo:", ""] + build_choice_lines(
        placebo_results, [model["name"] for model in config["placebo"]["models"]])
    return "\n".join(lines).rstrip() + "\n"
