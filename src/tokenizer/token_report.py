"""Report of the vocabulary: how many numbers, how often each one is used, and on which days."""

import numpy as np

from src.eda.report_text import build_table, duration_text, number_text, percent_text
from src.tokenizer.fields import FIELD_NAMES, FIRST_VALUE_ID, NONE_ID, TARGET
from src.tokenizer.vocabulary import ALL_MARKETS

DURATION_FIELDS = ["gap_ns", "market_gap_ns", "order_age_ns"]


def add_sessions(counts_by_session, session_names, field):
    """Uses of each number over several sessions: array [market, number]."""
    return sum(counts_by_session[name][field] for name in session_names)


def to_shares(counts):
    """Counts of one market -> shares."""
    return counts / counts.sum()


def entropy_bits(shares):
    """Entropy in bits: what a model that knows only the frequencies must still guess."""
    used = shares[shares > 0]
    return float(np.sum(used * np.log2(1 / used)))


def value_text(field, value):
    """A bound with its unit."""
    if field in DURATION_FIELDS:
        if value == 0:
            return "0"
        return duration_text(value)
    if field == "minute_of_session":
        minute_of_day = (value + 18 * 60) % (24 * 60)
        return "{:02d}:{:02d}".format(minute_of_day // 60, minute_of_day % 60)
    return "{:,}".format(value)


def group_text(field, lowest, highest):
    """Name of a group."""
    if lowest is not None and lowest == highest:
        return value_text(field, lowest)
    if lowest is None:
        return "up to " + value_text(field, highest)
    if field in DURATION_FIELDS:
        start_text = "above " + value_text(field, lowest - 1)      # the bound of the group before
    else:
        start_text = "from " + value_text(field, lowest)
    if highest is None:
        return start_text
    return start_text + " to " + value_text(field, highest)


def list_ids(vocabulary, field):
    """Lists (number, scope, name) for every number of a field, [PAD] excluded."""
    rows = [(NONE_ID, ALL_MARKETS, "no value")]
    description = vocabulary.fields[field]
    for number in range(FIRST_VALUE_ID, description["id_count"]):
        if "categories" in description:
            rows.append((number, ALL_MARKETS, description["categories"][number - FIRST_VALUE_ID]))
        else:
            scope, lowest, highest = vocabulary.describe_id(field, number)
            rows.append((number, scope, group_text(field, lowest, highest)))
    return rows


def summary_section(vocabulary, counts_by_session, training):
    """One line per field."""
    rows = []
    for field in FIELD_NAMES:
        counts = add_sessions(counts_by_session, training, field)
        cells = [field, vocabulary.fields[field]["role"], vocabulary.id_count(field)]
        for market in range(len(vocabulary.market_names)):
            shares = to_shares(counts[market])
            cells.append(percent_text(shares[NONE_ID]))
            cells.append(number_text(entropy_bits(shares), 2))
        rows.append(cells)
    headers = ["Field", "Role", "Numbers"]
    for name in vocabulary.market_names:
        headers.extend(["No value, " + name, "Entropy (bits), " + name])
    return ["## Fields", ""] + build_table(headers, rows)


def target_entropy(vocabulary, counts_by_session, training, market, time_field):
    """Sum of the entropies of the predicted fields, with only one of the two times."""
    total = 0.0
    for field in FIELD_NAMES:
        is_other_time = field in ["gap_ns", "market_gap_ns"] and field != time_field
        if vocabulary.fields[field]["role"] == TARGET and field != "market" and not is_other_time:
            counts = add_sessions(counts_by_session, training, field)
            total = total + entropy_bits(to_shares(counts[market]))
    return total


def entropy_section(vocabulary, counts_by_session, training):
    """What the phase 8 model must beat."""
    lines = ["## First reference for phase 8", ""]
    lines.append("Sum of the entropies of the predicted fields, market excluded: the loss of a model that knows "
                 "only the frequencies of each market, on the training days. The transformer must be clearly below.")
    lines.append("")
    rows = []
    for market, name in enumerate(vocabulary.market_names):
        value = target_entropy(vocabulary, counts_by_session, training, market, "market_gap_ns")
        rows.append([name, number_text(value, 2)])
    return lines + build_table(["Market", "Bits per message"], rows)


def session_distance(counts_by_session, session_name, training, field, market):
    """Share of the tokens that would have to change group to look like the training days."""
    reference = to_shares(add_sessions(counts_by_session, training, field)[market])
    shares = to_shares(counts_by_session[session_name][field][market])
    return float(np.sum(np.abs(shares - reference)) / 2)


def drift_section(vocabulary, counts_by_session, training, others):
    """Do the other days look like the training days?"""
    headers = ["Field"]
    for name in others:
        for market_name in vocabulary.market_names:
            headers.append(name[5:] + " " + market_name)
    rows = []
    for field in FIELD_NAMES:
        if field != "market":
            cells = [field]
            for name in others:
                for market in range(len(vocabulary.market_names)):
                    cells.append(percent_text(session_distance(counts_by_session, name, training, field, market)))
            rows.append(cells)
    text = ("Share of the messages that would have to change group to get the frequencies of the training days. "
            "0% = same frequencies. The number of messages per half hour changes each day, so "
            "`minute_of_session` moves too.")
    return ["## Other days against the training days", "", text, ""] + build_table(headers, rows)


def group_section(vocabulary, counts_by_session, training, others, field):
    """Uses of each number of one field."""
    headers = ["Group", "Number", "Bounds of"]
    for name in vocabulary.market_names:
        headers.extend([name + ", training", name + ", other days"])
    training_counts = add_sessions(counts_by_session, training, field)
    other_counts = add_sessions(counts_by_session, others, field)
    rows = []
    for number, scope, text in list_ids(vocabulary, field):
        cells = [text, number, scope]
        for market, name in enumerate(vocabulary.market_names):
            if scope in [ALL_MARKETS, name]:
                cells.append(percent_text(to_shares(training_counts[market])[number], 2))
                cells.append(percent_text(to_shares(other_counts[market])[number], 2))
            else:
                cells.extend(["", ""])
        rows.append(cells)
    return ["### " + field, ""] + build_table(headers, rows)


def build_report(config, vocabulary, counts_by_session):
    """Builds the full report as text."""
    training = config["training_sessions"]
    others = [name for name in counts_by_session if name not in training]
    token_count = 0
    for counts in counts_by_session.values():
        token_count = token_count + int(counts["market"].sum()) + 1
    lines = ["# Phase 7: tokenizer, version " + vocabulary.content["version"], ""]
    lines.extend(["Written by `scripts/build_tokens.py`. Do not edit by hand.", ""])
    lines.append("- " + "{:,}".format(token_count) + " tokens in " + str(len(counts_by_session)) + " sessions, "
                 + str(len(FIELD_NAMES)) + " fields per token.")
    lines.append("- Bounds fitted on " + ", ".join(training) + " only. A group with less than "
                 + percent_text(config["min_group_share"]) + " of the tokens is merged with a neighbour.")
    lines.append("- 0 = `[PAD]`, 1 = no value. The book is the one after the message.")
    lines.append("- These numbers describe the tokens. They say nothing about what can be predicted.")
    lines.append("")
    lines.extend(summary_section(vocabulary, counts_by_session, training))
    lines.extend(entropy_section(vocabulary, counts_by_session, training))
    if len(others) > 0:
        lines.extend(drift_section(vocabulary, counts_by_session, training, others))
        lines.extend(["## Uses of each number", ""])
        for field in FIELD_NAMES:
            lines.extend(group_section(vocabulary, counts_by_session, training, others, field))
    return "\n".join(lines).rstrip("\n") + "\n"
