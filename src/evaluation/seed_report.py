"""Report of phase 9: how much does the seed change the skill, and is the NQ + ES model above this luck?"""

import numpy as np

from src.eda.report_text import build_table, percent_text
from src.evaluation.baseline_report import ALL_ROUNDS, interval_text
from src.evaluation.probing_report import build_choice_lines, build_losses, build_skill_lines, list_names


def compare_with_seeds(seed_skills, tested_skill, smallest_gain):
    """The rule of the journal. Returns (luck, gain over the mean of the seeds, is the rule reached).

    Example: seeds 3.4%, 3.1% and 3.6%, tested model 3.7%. Luck 0.5 point, gain 0.33 point: not reached.
    """
    luck = max(seed_skills) - min(seed_skills)
    gain = tested_skill - float(np.mean(seed_skills))
    return luck, gain, gain >= smallest_gain and tested_skill > max(seed_skills)


def build_seed_lines(config, losses):
    """The luck of the seeds, and the place of the tested model."""
    skills = {name: losses.skill(name, "naive", None, ALL_ROUNDS, config)[0] for name in losses.versions}
    seed_skills = [skills[name] for name in config["seed_models"]]
    tested = config["tested_model"]
    luck, gain, is_reached = compare_with_seeds(seed_skills, skills[tested], config["smallest_gain"])
    verdict = "not reached"
    if is_reached:
        verdict = "**reached**"
    rows = [
        ["Mean skill of the seeds", percent_text(float(np.mean(seed_skills)), 2)],
        ["Luck: highest minus lowest seed", percent_text(luck, 2)],
        [tested + " minus the mean of the seeds", percent_text(gain, 2)],
        ["Rule: at least " + percent_text(config["smallest_gain"], 0) + " above the mean, and above the best seed",
         verdict],
    ]
    return build_table(["", "Value"], rows)


def build_difference_lines(config, losses):
    """The tested model against each seed, and each model against the hand-made features."""
    tested = config["tested_model"]
    pairs = [(tested, name) for name in config["seed_models"]]
    pairs += [(name, "V3") for name in config["seed_models"] + [tested]]
    rows = []
    for better, reference in pairs:
        rows.append([better + " against " + reference] + [
            interval_text(losses.skill(better, reference, part, ALL_ROUNDS, config)) for part in [None, 0, 1]])
    return build_table(["Models", "Difference", "Size part", "Direction part"], rows)


def build_seed_report(config, results):
    """The whole report, in Markdown."""
    lines = [
        "# Phase 9: seeds and ES on the price, " + config["market"], "",
        "Written by `scripts/run_probing_seeds.py`. Do not edit by hand. The rules and the conclusions are in "
        "`reports/JOURNAL.md`.", "",
        "- A1, A2, A3: transformers of NQ alone, seeds 1 to 3. C1: transformer of NQ + ES, seed 1.",
        "- Each one = P0 + its state vector. P0, V1, V3: logistic regressions of phase 6.",
        "- One round, one test day: " + config["rounds"][0]["test"] + ". So `Both rounds` = this day.",
        "- Intervals: 95%, blocks of " + str(config["block_seconds"] // 60) + " minutes. They do not contain the luck "
        "of the seed.", "",
    ]
    for test_config in config["tests"]:
        losses = build_losses(config, test_config, results, list_names(config))
        lines += ["## " + test_config["name"] + ": " + str(test_config["horizon_seconds"]) + " s, "
                  + "-".join(test_config["window"]) + ", " + str(len(np.unique(losses.blocks))) + " blocks", ""]
        lines += build_skill_lines(config, losses)
        lines += build_seed_lines(config, losses)
        lines += build_difference_lines(config, losses)
    lines += ["## Penalties", ""] + build_choice_lines(results, [model["name"] for model in config["models"]])
    return "\n".join(lines).rstrip() + "\n"
