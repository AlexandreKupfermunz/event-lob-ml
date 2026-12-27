"""Report of the same-day learning test. No PyTorch here."""

import numpy as np

from src.continual.same_day_measures import EVERY_COLUMN, FIRST_COLUMN
from src.continual.same_day_plan import (CONTINUOUS, FROZEN, NIGHTLY, TODAY, TUNED_VERSIONS, WEEK, YESTERDAY,
                                         choose_settings, list_measured_days, list_measured_slots, plan_day,
                                         plan_frozen_day, plan_measure_week, plan_settings_week)
from src.continual.setting_choice import list_settings
from src.eda.report_text import build_table, minute_text, number_text
from src.evaluation.blocks import ratio_interval

VERSIONS = [FROZEN, TODAY, YESTERDAY, NIGHTLY, CONTINUOUS]
# (version, compared with, question). The first pair is the main test.
COMPARISONS = [(TODAY, YESTERDAY, "Main test: does the same day help more than the day before?"),
               (CONTINUOUS, NIGHTLY, "Does the same day still add something to the days before?"),
               (NIGHTLY, FROZEN, "Does the recent past help?"),
               (TODAY, FROZEN, "Does the same day help?"),
               (YESTERDAY, FROZEN, "Does the day before help?"),
               (CONTINUOUS, TODAY, "Does it help to keep the days before?")]


def find_plans(plans, version):
    """Runs that contain the measures of a version."""
    if version in [NIGHTLY, CONTINUOUS]:
        return plans[WEEK]
    return plans[version]


def compare(config, measures, plans, version, other, columns=EVERY_COLUMN, day=None):
    """Bits of the other version minus bits of the version, with an interval. Above 0 = the version is better."""
    sums, counts, numbers = measures.add_blocks(find_plans(plans, version), version, columns, day)
    other_sums, other_counts, other_numbers = measures.add_blocks(find_plans(plans, other), other, columns, day)
    if not np.array_equal(counts, other_counts) or not np.array_equal(numbers, other_numbers):
        raise ValueError("Two versions are not measured on the same messages")
    return ratio_interval(other_sums - sums, counts, numbers, config["draw_count"], config["draw_seed"])


def interval_text(values):
    """Value and 95% interval, in bits, with the sign."""
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(*values)


def list_day_gains(config, measures, plans, version, other):
    """Gain of each day of the measure week."""
    return [compare(config, measures, plans, version, other, day=day)[0]
            for _, day in list_measured_days(config["measure_week"])]


def judge_main_test(config, measures, plans):
    """The rule of the journal. Returns (is it a success, sentence)."""
    gain, low, _ = compare(config, measures, plans, TODAY, YESTERDAY)
    day_gains = list_day_gains(config, measures, plans, TODAY, YESTERDAY)
    is_large = gain >= config["smallest_gain_bits"]
    is_success = is_large and low > 0 and min(day_gains) > 0
    if is_success:
        verdict = "**Success: the three conditions are reached.**"
    else:
        verdict = "**Not proven: at least one condition is not reached.**"
    text = ("{} Gain {:+.4f} bit ({} needed), low end of the interval {:+.4f} (above 0 needed), "
            "{} days of {} above 0 (all needed).")
    return is_success, text.format(verdict, gain, config["smallest_gain_bits"], low,
                                   sum(value > 0 for value in day_gains), len(day_gains))


def build_choice_lines(config, measures, chosen):
    """The tries of the settings week."""
    pairs = list_measured_days(config["settings_week"])
    frozen = measures.bits([plan_frozen_day(config, day) for _, day in pairs], FROZEN)
    rows = [[FROZEN, "", "", number_text(frozen, 4), "0", ""]]
    for version in TUNED_VERSIONS:
        for setting in list_settings(config):
            plans = [plan_day(config, version, setting, day_before, day) for day_before, day in pairs]
            minutes = sum(measures.read(plan)["learning_seconds"] for plan in plans) / 60
            mark = ""
            if setting == chosen[version]:
                mark = "**kept**"
            rows.append([version, str(setting.learning_rate), str(setting.passes),
                         number_text(measures.bits(plans, version), 4), number_text(minutes, 1), mark])
    return ["## Settings, chosen on the week of " + config["settings_week"], "",
            "Each version keeps its lowest loss. These losses are a little too good: best of several tries.", ""
            ] + build_table(["Version", "Learning rate", "Passes", "Bits per message", "Minutes", ""], rows)


def build_version_table(config, measures, plans):
    """One line per version, on the measure week."""
    days = [day for _, day in list_measured_days(config["measure_week"])]
    rows = []
    for version in VERSIONS:
        version_plans = find_plans(plans, version)
        rows.append([version, number_text(measures.bits(version_plans, version), 4),
                     number_text(measures.bits(version_plans, version, FIRST_COLUMN), 4)]
                    + [number_text(measures.bits(version_plans, version, day=day), 4) for day in days])
    return build_table(["Bits per message", "Every message", "First message of each event"] + days, rows)


def build_comparison_table(config, measures, plans):
    """The differences, with the gain of each day."""
    days = [day for _, day in list_measured_days(config["measure_week"])]
    rows = []
    for version, other, question in COMPARISONS:
        rows.append([question + " " + version + " against " + other,
                     interval_text(compare(config, measures, plans, version, other)),
                     interval_text(compare(config, measures, plans, version, other, FIRST_COLUMN))]
                    + ["{:+.4f}".format(value) for value in list_day_gains(config, measures, plans, version, other)])
    return build_table(["Gain in bits (above 0 = better)", "Every message", "First message of each event"] + days,
                       rows)


def build_slot_table(config, measures, plans):
    """Bits per message of each half hour, all the days together."""
    rows = []
    for slot in list_measured_slots(config):
        rows.append([minute_text(slot * config["slot_minutes"])]
                    + [number_text(measures.bits(find_plans(plans, version), version, slots=[slot]), 4)
                       for version in VERSIONS])
    return build_table(["Half hour from"] + VERSIONS, rows)


def build_amount_lines(measures, plans):
    """What was learned. `today` and `yesterday` must have the same number of blocks."""
    rows = []
    for name in TUNED_VERSIONS + [WEEK]:
        contents = [measures.read(plan) for plan in plans[name]]
        rows.append([name, "{:,}".format(sum(content["blocks"] for content in contents)),
                     number_text(sum(content["learning_seconds"] for content in contents) / 60, 1)])
    if rows[0][1] != rows[1][1]:
        # Two settings with another number of passes: then the amounts are different.
        note = "`today` and `yesterday` do not keep the same number of passes, so they do not read the same amount."
    else:
        note = "`today` and `yesterday` read the same number of blocks."
    return ["### What was learned", "", note + " `week` gives `nightly` and `continuous`.", ""
            ] + build_table(["Run", "Blocks", "Minutes of learning"], rows)


def build_report(config, measures):
    """The whole report, from the saved measures."""
    chosen = choose_settings(config, measures.bits)
    plans = plan_measure_week(config, chosen)
    lines = [
        "# Same-day learning test", "",
        "Written by `scripts/report_same_day.py`. Do not edit by hand. The rules are in the journal (2026-12-27).",
        "", "- Stream: {}. Every message from {} to {} New York, Tuesday to Friday.".format(
            config["stream"], config["measure_from"], config["measure_until"]),
        "- Loss of the next message in bits per message: lower is better.",
        "- Intervals: 95%, blocks of {} min. They do not describe the luck from one week to another.".format(
            config["block_minutes"]),
        "- A difference below {} bit means nothing (noise of bfloat16).".format(config["noise_bits"]),
        "- The learning is supposed to take no time. In reality, it ends a little after the start of the next slot.",
        "- Nothing here says anything about the price.", "",
    ]
    lines += build_choice_lines(config, measures, chosen)
    lines += ["## Result, week of " + config["measure_week"], "", judge_main_test(config, measures, plans)[1], ""]
    lines += build_version_table(config, measures, plans)
    lines += ["### Differences", "", "Only the first line has a rule of success.", ""]
    lines += build_comparison_table(config, measures, plans)
    lines += ["### By half hour", ""] + build_slot_table(config, measures, plans)
    lines += build_amount_lines(measures, plans)
    return "\n".join(lines).rstrip() + "\n"


def list_missing_runs(config, measures):
    """Names of the runs that are not complete."""
    needed = [plan_frozen_day(config, day) for _, day in list_measured_days(config["settings_week"])]
    needed += plan_settings_week(config)
    missing = [plan.name for plan in needed if measures.is_missing(plan)]
    if len(missing) > 0:
        return missing
    for plans in plan_measure_week(config, choose_settings(config, measures.bits)).values():
        missing += [plan.name for plan in plans if measures.is_missing(plan)]
    return missing
