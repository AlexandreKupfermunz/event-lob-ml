"""Report of phase 10 on the prototype week: adaptation, forgetting, cost. No PyTorch here."""

import numpy as np

from src.continual.day_measure import measure_path, read_measure, read_run
from src.continual.model_names import (FROZEN, TUNED_METHODS, UPDATE_METHODS, choose_settings, list_all_days,
                                       list_step_models, name_update)
from src.continual.setting_choice import list_settings
from src.continual.update_blocks import CONTROL, NAIVE, REPLAY, RETRAINED
from src.eda.report_text import build_table, number_text
from src.evaluation.blocks import ratio_interval
from src.evaluation.token_loss import FIRST_OF_EVENT

METHODS = [FROZEN] + UPDATE_METHODS + [RETRAINED]
# (method, compared with). The first pair is the main comparison.
COMPARISONS = [(NAIVE, CONTROL), (REPLAY, CONTROL), (NAIVE, FROZEN), (REPLAY, FROZEN), (CONTROL, FROZEN),
               (RETRAINED, FROZEN), (REPLAY, NAIVE)]
EVERY_COLUMN = [0, 1]
FIRST_COLUMN = [1]


class Measures:
    """Reads each measure once."""

    def __init__(self, folder):
        self.folder = folder
        self.saved = {}

    def read(self, model_name, day):
        """DayMeasure of a model."""
        if (model_name, day) not in self.saved:
            self.saved[(model_name, day)] = read_measure(self.folder, model_name, day)[0]
        return self.saved[(model_name, day)]

    def total(self, model_name, day):
        """Bits per message, every message."""
        return self.read(model_name, day).table.total()

    def add_blocks(self, model_names, days, columns):
        """Sums of bits (mean of the models), numbers of messages and numbers of the blocks of time."""
        sums = []
        counts = []
        numbers = []
        for day in days:
            measures = [self.read(name, day) for name in model_names]
            for measure in measures:
                if not np.array_equal(measure.block_counts, measures[0].block_counts):
                    raise ValueError("Two models are not measured on the same messages: " + day)
            sums.append(np.mean([measure.block_sums[:, columns].sum(axis=1) for measure in measures], axis=0))
            counts.append(measures[0].block_counts[:, columns].sum(axis=1))
            numbers.append(measures[0].block_numbers)
        return np.concatenate(sums), np.concatenate(counts), np.concatenate(numbers)

    def bits(self, model_names, days, columns=EVERY_COLUMN):
        """Bits per message on some days together, mean of the models."""
        sums, counts, _ = self.add_blocks(model_names, days, columns)
        return sums.sum() / counts.sum()


def compare(config, measures, models, other_models, days, columns=EVERY_COLUMN):
    """Bits of the other models minus bits of the models, with an interval. Above 0 = the models are better."""
    sums, counts, numbers = measures.add_blocks(models, days, columns)
    other_sums, other_counts, _ = measures.add_blocks(other_models, days, columns)
    if not np.array_equal(counts, other_counts):
        raise ValueError("Two methods are not measured on the same messages")
    return ratio_interval(other_sums - sums, counts, numbers, config["draw_count"], config["draw_seed"])


def interval_text(values):
    """Value and 95% interval, in bits, with the sign."""
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(*values)


def minutes_text(measures, model_names):
    """Mean minutes of training of the models."""
    seconds = [read_run(measures.folder, name)["training_seconds"] for name in model_names]
    if None in seconds:
        return "n/a"
    return number_text(np.mean(seconds) / 60, 1)


def seed_text(measures, model_names, days):
    """Highest minus lowest loss of the seeds."""
    if len(model_names) < 2:
        return "one seed"
    losses = [measures.bits([name], days) for name in model_names]
    return number_text(max(losses) - min(losses), 4)


def build_choice_lines(config, measures, chosen):
    """The tries of the first step."""
    step_config = config["steps"][0]
    rows = []
    for method in TUNED_METHODS:
        for setting in list_settings(config["update"]):
            name = name_update(step_config["name"], method, setting, step_config["seeds"][0])
            mark = ""
            if setting == chosen[method]:
                mark = "**kept**"
            rows.append([method, str(setting.learning_rate), str(setting.passes),
                         number_text(measures.total(name, step_config["measure_day"]), 4),
                         minutes_text(measures, [name]), mark])
    return ["## Settings, chosen on " + step_config["measure_day"], "",
            "Within {} bit of the best one, the cheapest setting is kept.".format(config["update"]["equal_bits"]), ""
            ] + build_table(["Method", "Learning rate", "Passes", "Bits per message", "Minutes", ""], rows)


def build_method_table(measures, step_config, models):
    """One line per method."""
    measure_day = [step_config["measure_day"]]
    rows = []
    for method in METHODS:
        names = models[method]
        minutes = "0"
        if method != FROZEN:
            minutes = minutes_text(measures, names)
        rows.append([method, number_text(measures.bits(names, measure_day), 4),
                     number_text(measures.bits(names, measure_day, FIRST_COLUMN), 4),
                     number_text(measures.bits(names, [step_config["update_day"]]), 4),
                     number_text(measures.bits(names, step_config["old_days"]), 4), minutes,
                     seed_text(measures, names, measure_day), seed_text(measures, names, step_config["old_days"])])
    return build_table(["Method", "Measure day", "Measure day, first of event", "Update day", "Old days", "Minutes",
                        "Luck, measure day", "Luck, old days"], rows)


def build_comparison_table(config, measures, step_config, models):
    """Differences on the measure day."""
    rows = []
    for method, other in COMPARISONS:
        row = [method + " against " + other]
        for columns in [EVERY_COLUMN, FIRST_COLUMN]:
            row.append(interval_text(compare(config, measures, models[method], models[other],
                                             [step_config["measure_day"]], columns)))
        rows.append(row)
    return build_table(["Gain in bits (above 0 = better)", "Every message", "First message of each event"], rows)


def build_forgetting_table(config, measures, step_config, models):
    """Loss after the update minus loss before, on the old days."""
    groups = [("All the old days", step_config["old_days"])] + [(day, [day]) for day in step_config["old_days"]]
    rows = []
    for method in UPDATE_METHODS:
        row = [method]
        for _, days in groups:
            # Frozen = the model before the update.
            row.append(interval_text(compare(config, measures, models[FROZEN], models[method], days)))
        rows.append(row)
    return build_table(["Forgetting in bits (above 0 = forgotten)"] + [name for name, _ in groups], rows)


def build_window_table(measures, step_config, models):
    """Bits per message of each part of the measure day."""
    day = step_config["measure_day"]
    window_names = measures.read(models[FROZEN][0], day).table.window_names
    rows = []
    for window_name in window_names:
        row = [window_name]
        for method in METHODS:
            losses = [measures.read(name, day).table.total(window_name=window_name) for name in models[method]]
            row.append(number_text(np.mean(losses), 4))
        rows.append(row)
    return build_table(["Part of the measure day"] + METHODS, rows)


def share_text(measures, step_config, models, method):
    """Part of the gain of the full retraining that an update gets."""
    days = [step_config["measure_day"]]
    frozen = measures.bits(models[FROZEN], days)
    full_gain = frozen - measures.bits(models[RETRAINED], days)
    if full_gain <= 0:
        return method + ": the full retraining does not beat the frozen model, so no share can be computed"
    share = (frozen - measures.bits(models[method], days)) / full_gain
    return "{}: {:.0f}% of the gain of the full retraining".format(method, 100 * share)


def build_step_lines(config, measures, step_config, chosen):
    """One step of the experiment."""
    models = list_step_models(step_config, chosen)
    lines = ["## " + step_config["name"] + ": update on " + step_config["update_day"] + ", measured on "
             + step_config["measure_day"], "",
             "Old days: " + ", ".join(step_config["old_days"]) + ". Mean of the seeds: "
             + ", ".join(str(seed) for seed in step_config["seeds"])
             + ". Luck = highest minus lowest seed.", ""]
    lines += build_method_table(measures, step_config, models)
    lines += ["### Adaptation", "", "Main comparison: naive against control (the same number of steps, on the old "
              "days).", ""]
    lines += build_comparison_table(config, measures, step_config, models)
    for method in [NAIVE, REPLAY, CONTROL]:
        lines.append("- " + share_text(measures, step_config, models, method))
    lines += ["", "### Forgetting", ""] + build_forgetting_table(config, measures, step_config, models)
    lines += ["### By part of the day", ""] + build_window_table(measures, step_config, models)
    return lines


def build_check_lines(config, measures):
    """Losses already known from phase 8."""
    rows = []
    for known in config["known_losses"]:
        rows.append([known["model"] + ", " + known["day"], number_text(known["bits"], 3),
                     number_text(measures.total(known["model"], known["day"]), 3)])
    return ["## Check: losses of phase 8 found again", ""] + build_table(["Model and day", "Phase 8", "Here"], rows)


def build_report(config, folder):
    """The whole report, from the saved measures."""
    measures = Measures(folder)
    chosen = choose_settings(config, measures.total)
    lines = [
        "# Phase 10 on the prototype week: continual learning", "",
        "Written by `scripts/report_continual.py`. Do not edit by hand. The rules are in the journal (2026-12-25).",
        "", "- This week tests the code and the method. Two test days: no research conclusion.",
        "- Stream: " + config["stream"] + ". Loss of the next message in bits per message: lower is better.",
        "- Intervals: 95%, blocks of {} min. They describe the luck inside one day, not from one day to another."
        .format(config["block_minutes"]),
        "- The gain of the chosen setting at the first step is a little too good: it is the best of several tries.",
        "- Nothing here says anything about the price.", "",
    ]
    lines += build_choice_lines(config, measures, chosen)
    for step_config in config["steps"]:
        lines += build_step_lines(config, measures, step_config, chosen)
    lines += build_check_lines(config, measures)
    return "\n".join(lines).rstrip() + "\n"


def list_missing_measures(config, folder):
    """Measures of the settings and of the chosen models that do not exist yet."""
    first = config["steps"][0]
    needed = [(name_update(first["name"], method, setting, first["seeds"][0]), first["measure_day"])
              for method in TUNED_METHODS for setting in list_settings(config["update"])]
    missing = [pair for pair in needed if not measure_path(folder, *pair).exists()]
    if len(missing) > 0:
        return missing
    chosen = choose_settings(config, Measures(folder).total)
    for step_config in config["steps"]:
        for names in list_step_models(step_config, chosen).values():
            needed += [(name, day) for name in names for day in list_all_days(step_config)]
    return [pair for pair in needed if not measure_path(folder, *pair).exists()]
