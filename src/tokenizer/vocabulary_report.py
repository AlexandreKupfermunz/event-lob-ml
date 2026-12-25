"""Report of a vocabulary fitted on several weeks: its bounds, its groups, and the version before."""

import numpy as np

from src.eda.report_text import build_table, percent_text
from src.tokenizer import groups
from src.tokenizer.token_report import group_text, value_text
from src.tokenizer.vocabulary import signed_candidates


def list_tables(vocabulary):
    """(field, table) for every table of groups."""
    tables = []
    for field, description in vocabulary.fields.items():
        for table in description.get("tables", []):
            tables.append((field, table))
    return tables


def group_shares(builder, field, table):
    """Share of the messages in each final group: array [week, group]. The two pooled fields are averaged."""
    candidates = signed_candidates(builder.config["candidate_bounds"][field])
    shares = builder.candidate_shares(field, table["market"])
    last_candidate = candidates[-1] + 1                  # a value of the last candidate group
    places = groups.find_groups(table["upper_bounds"], np.array(candidates + [last_candidate]))
    result = np.zeros((len(shares), len(table["upper_bounds"]) + 1))
    for candidate, group in enumerate(places):
        result[:, group] += shares[:, candidate]
    return result


def find_old_bounds(previous, field, market):
    """Bounds of the same table in the version before."""
    for old_field, table in list_tables(previous):
        if old_field == field and table["market"] == market:
            return table["upper_bounds"]
    raise ValueError("Not in the version before: " + field + ", " + market)


def bounds_text(field, bounds):
    """A list of bounds as text."""
    if len(bounds) == 0:
        return "none"
    return ", ".join(value_text(field, bound) for bound in bounds)


def change_section(vocabulary, previous):
    """Which bounds are new, and which ones have disappeared."""
    rows = []
    for field, table in list_tables(vocabulary):
        old_bounds = find_old_bounds(previous, field, table["market"])
        added = [bound for bound in table["upper_bounds"] if bound not in old_bounds]
        removed = [bound for bound in old_bounds if bound not in table["upper_bounds"]]
        if len(added) + len(removed) > 0:
            rows.append([field, table["market"], bounds_text(field, added), bounds_text(field, removed)])
    lines = ["## Changes since version " + previous.content["version"], ""]
    if len(rows) == 0:
        return lines + ["No change.", ""]
    return lines + ["A bound is the highest value of its group.", ""] + build_table(
        ["Field", "Market", "New bounds", "Removed bounds"], rows)


def group_section(vocabulary, builder):
    """Share of each group, week by week."""
    weeks = vocabulary.content["training_weeks"]
    lines = ["## Share of the messages in each group", "",
             "The missing part of 100% has no value for this field. "
             "The two best sizes are counted together: the table shows their mean.", ""]
    for field, table in list_tables(vocabulary):
        shares = group_shares(builder, field, table)
        rows = []
        for group in range(shares.shape[1]):
            number = table["first_id"] + group
            _, lowest, highest = vocabulary.describe_id(field, number)
            cells = [group_text(field, lowest, highest), number, percent_text(shares[:, group].max(), 2)]
            cells += [percent_text(share, 2) for share in shares[:, group]]
            rows.append(cells)
        lines += ["### " + field + ", " + table["market"], ""]
        lines += build_table(["Group", "Number", "Best week"] + weeks, rows)
    return lines


def build_report(vocabulary, builder, previous):
    """Builds the full report as text."""
    content = vocabulary.content
    lines = [
        "# Vocabulary, version " + content["version"], "",
        "Written by `scripts/fit_vocabulary.py`. Do not edit by hand.", "",
        "- Fitted on " + str(len(content["training_weeks"])) + " training weeks: "
        + ", ".join(content["training_weeks"]) + ".",
        "- A group with less than " + percent_text(content["min_group_share"])
        + " of the messages in every week is merged with a neighbour. One week is enough to keep it.",
        "- These numbers describe the messages. They say nothing about what can be predicted.", "",
    ]
    lines += change_section(vocabulary, previous)
    lines += group_section(vocabulary, builder)
    return "\n".join(lines).rstrip("\n") + "\n"
