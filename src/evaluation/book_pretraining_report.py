"""Report of the pre-training with the levels of the book: with against without, on the same messages."""

import numpy as np

from src.eda.report_text import build_table, number_text
from src.evaluation.pretraining_report import build_history_table
from src.evaluation.token_loss import EVERY_MESSAGE, FIRST_OF_EVENT
from src.evaluation.week_pretraining_report import mean_loss


def check_same_messages(tables, other_tables):
    """The two models must be measured on exactly the same messages."""
    if list(tables) != list(other_tables):
        raise ValueError("The two models are not measured on the same days")
    for day, table in tables.items():
        if not np.array_equal(table.counts, other_tables[day].counts):
            raise ValueError("The two models are not measured on the same messages: " + day)


def judge_book(with_book, without_book, smallest_gain):
    """Rule of the journal. Returns (is it reached, sentence)."""
    gain = mean_loss(without_book) - mean_loss(with_book)
    is_reached = gain >= smallest_gain
    if is_reached:
        verdict = "**The book helps to predict the next message: the rule is reached.**"
    else:
        verdict = "**The rule is not reached.**"
    return is_reached, "The book wins {:+.3f} bit, and {} are needed. {}".format(gain, smallest_gain, verdict)


def gain_text(value):
    """A gain with its sign."""
    if not np.isfinite(value):
        return "n/a"
    return "{:+.3f}".format(value)


def build_day_table(with_book, without_book):
    """One line per day, then the mean of the days."""
    losses = np.array([[tables[day].total(messages=messages) for messages in [EVERY_MESSAGE, FIRST_OF_EVENT]
                        for tables in [without_book, with_book]] for day in with_book])
    rows = []
    for name, values in list(zip(with_book, losses)) + [("Mean of the days", losses.mean(axis=0))]:
        rows.append([name, number_text(values[0], 3), number_text(values[1], 3), gain_text(values[0] - values[1]),
                     number_text(values[2], 3), number_text(values[3], 3), gain_text(values[2] - values[3])])
    return build_table(["Day", "Without", "With", "Gain", "First of event, without", "First of event, with",
                        "First of event, gain"], rows)


def build_part_table(title, names, read_loss, with_book, without_book):
    """Mean of the days for each field or each part of the day. read_loss(table, name) gives bits."""
    rows = []
    for name in names:
        old = np.mean([read_loss(table, name) for table in without_book.values()])
        new = np.mean([read_loss(table, name) for table in with_book.values()])
        rows.append([name, number_text(old, 3), number_text(new, 3), gain_text(old - new)])
    return build_table([title, "Without", "With", "Gain"], rows)


def build_report(config, with_book, without_book, history):
    """with_book, without_book: day -> LossTable. Only complete measures are used."""
    check_same_messages(with_book, without_book)
    first_table = next(iter(with_book.values()))
    lines = [
        "# Pre-training with the 10 levels of the book", "",
        "Written by `scripts/report_book_pretraining.py`. Do not edit by hand. The rules are in the journal "
        "(2026-12-27).", "",
        "- Stream: {}. Same sessions, seed, passes and blocks for the two models. Only the book is different.".format(
            config["stream"]),
        "- Bits per message, every message of each validation day: lower is better. The final test is not read.",
        "- One seed. A good loss on the next message does not show that the price can be predicted.", "",
        "## Result", "",
        judge_book(with_book, without_book, config["book_choice"]["smallest_gain_bits"])[1], "",
    ]
    lines += build_day_table(with_book, without_book)
    lines += ["## By field", ""] + build_part_table(
        "Field", first_table.field_names, lambda table, name: table.total(field_names=[name]), with_book, without_book)
    lines += ["## By part of the day", ""] + build_part_table(
        "New York time", first_table.window_names, lambda table, name: table.total(window_name=name), with_book,
        without_book)
    lines += ["## Training with the book", "", "`Validation` = the fixed sample of blocks.", ""]
    lines += build_history_table(history)
    return "\n".join(lines).rstrip() + "\n"
