"""Report of the pre-training: transformer against the best simple reference, on the same messages."""

from src.eda.report_text import build_table, number_text
from src.evaluation.token_loss import EVERY_MESSAGE, FIRST_OF_EVENT

# Number of messages already read, both limits included.
PAST_LIMITS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 1500, 2048, 3000, 3650]


def yes_or_no(is_true):
    """Text of a rule."""
    if is_true:
        return "yes"
    return "**no**"


def check_success(table, reference, needed_gain, window_names):
    """The rules fixed in the journal. Returns a list of (rule, transformer, reference, is it true)."""
    rules = []
    for messages in [EVERY_MESSAGE, FIRST_OF_EVENT]:
        loss = table.total(messages=messages)
        reference_loss = reference.total(messages=messages)
        rules.append(("At least {} bit below, {}".format(needed_gain, messages), loss, reference_loss,
                      loss <= reference_loss - needed_gain))
    for window_name in window_names:
        loss = table.total(window_name=window_name)
        reference_loss = reference.total(window_name=window_name)
        rules.append(("Below, " + window_name, loss, reference_loss, loss < reference_loss))
    return rules


def build_history_table(history):
    """One line per measure."""
    rows = []
    for measure in history:
        mark = ""
        if measure["is_best"]:
            mark = "best so far"
        rows.append([number_text(measure["passes"], 1), "{:,}".format(measure["step"]),
                     number_text(measure["training_bits"], 3), number_text(measure["validation_bits"], 3),
                     number_text(measure["validation_first_bits"], 3),
                     number_text((measure["training_seconds"] + measure["validation_seconds"]) / 60, 1), mark])
    return build_table(["Passes", "Steps", "Training", "Validation", "Validation, first of event", "Minutes", ""], rows)


def build_field_table(table, reference, messages):
    """Loss of each field."""
    means = table.field_means(messages=messages)
    reference_means = reference.field_means(messages=messages)
    rows = []
    for place, field in enumerate(table.field_names):
        rows.append([field, number_text(means[place], 3), number_text(reference_means[place], 3),
                     number_text(reference_means[place] - means[place], 3)])
    rows.append(["Sum", number_text(means.sum(), 3), number_text(reference_means.sum(), 3),
                 number_text(reference_means.sum() - means.sum(), 3)])
    return build_table(["Field", "Transformer", "Reference", "Gain"], rows)


def build_window_table(table, reference):
    """Loss of each part of the day."""
    rows = []
    for window_name in table.window_names:
        row = [window_name, "{:,}".format(table.message_count(window_name=window_name))]
        for messages in [EVERY_MESSAGE, FIRST_OF_EVENT]:
            row.append(number_text(table.total(window_name=window_name, messages=messages), 3))
            row.append(number_text(reference.total(window_name=window_name, messages=messages), 3))
        rows.append(row)
    return build_table(["Part of the day", "Messages", "Transformer", "Reference", "Transformer, first of event",
                        "Reference, first of event"], rows)


def build_past_table(past_loss, context_length):
    """Loss by number of messages already read."""
    rows = []
    first = 1
    for last in PAST_LIMITS:
        if last <= context_length:
            rows.append(["{:,} to {:,}".format(first, last), number_text(past_loss.mean(first, last), 3)])
            first = last + 1
    return build_table(["Messages already read", "Loss"], rows)


def describe_choice(config, results):
    """Which size is kept, with the rule of the journal."""
    if len(results) < 2:
        return "Only one size is trained: no choice yet."
    names = [size["name"] for size in config["sizes"]]
    small_loss = results[names[0]]["table"].total()
    medium_loss = results[names[1]]["table"].total()
    gain = small_loss - medium_loss
    if gain >= config["size_gain_bits"]:
        chosen = names[1]
    else:
        chosen = names[0]
    return "`{}` wins {:.3f} bit against `{}`, and {} are needed. **Size kept: `{}`.**".format(
        names[1], gain, names[0], config["size_gain_bits"], chosen)


def build_report(config, results, reference):
    """results: {size: {table, past_loss, history, is_finished, parameter_count, step}}."""
    lines = [
        "# Phase 8: pre-training on the next message", "",
        "Written by `scripts/report_pretraining.py`. Do not edit by hand.", "",
        "- Stream: " + config["stream"] + ". Training: " + ", ".join(config["training"]) + ". Validation: "
        + config["validation"] + ". The test day is not read.",
        "- Loss in bits per message: lower is better.",
        "- Reference: `" + config["best_reference"] + "`, on the same messages.",
        "- The validation day chooses the stop and the size, so its loss is a little too good.",
        "- A good loss on the next message does not show that the price can be predicted.", "",
        "## Choice of the size", "", describe_choice(config, results), "",
    ]
    for size_name, result in results.items():
        table = result["table"]
        lines += ["## Model `{}`, {:.1f} M parameters".format(size_name, result["parameter_count"] / 1e6), ""]
        if not result["is_finished"]:
            lines += ["**The training is not finished.**", ""]
        lines += ["Best model: step {:,}. Messages measured: {:,}.".format(result["step"], table.message_count()), "",
                  "### Rules of the journal", ""]
        rows = []
        for name, loss, reference_loss, is_true in check_success(table, reference, config["success_gain_bits"],
                                                                 table.window_names):
            rows.append([name, number_text(loss, 3), number_text(reference_loss, 3), yes_or_no(is_true)])
        lines += build_table(["Rule", "Transformer", "Reference", "Reached"], rows)
        lines += ["### Training", "", "`Training` = mean loss of the steps since the last measure, with all the "
                  "lengths of past. So it is not exactly comparable with the validation.", ""]
        lines += build_history_table(result["history"])
        lines += ["### By field, every message", ""] + build_field_table(table, reference, EVERY_MESSAGE)
        lines += ["### By field, first message of each event", ""] + build_field_table(table, reference, FIRST_OF_EVENT)
        lines += ["### By part of the day", ""] + build_window_table(table, reference)
        lines += ["### By length of the past", "", "If the loss stops falling, the older messages do not help to "
                  "predict the next one.", ""]
        lines += build_past_table(result["past_loss"], config["context"])
    return "\n".join(lines).rstrip() + "\n"
