"""The same tokens with up and down exchanged, for the mirror rows of phase 9.

What changes in a message:
- side: A becomes B, B becomes A;
- best bid size and best ask size are exchanged;
- imbalance and mid move change their sign.
The rest (action, distance, size, times, spread...) means the same thing on the two sides.
"""

import numpy as np

from src.tokenizer.fields import FIELD_COLUMNS

SIGNED_FIELDS = ["imbalance", "mid_move"]
EXCHANGED_FIELDS = ["best_bid_size", "best_ask_size"]


def check_equal_sides(bounds, field):
    """The group of +x must be the mirror of the group of -x. Example: [-2, -1, 0, 1]."""
    mirrored = [-bound - 1 for bound in reversed(bounds)]
    if mirrored != list(bounds):
        raise ValueError("The groups of this field are not the same on the two sides: " + field)


def build_sign_table(vocabulary, field):
    """Number of a group -> number of the group with the other sign. PAD and "no value" stay the same."""
    result = np.arange(vocabulary.id_count(field), dtype=np.uint8)
    for table in vocabulary.fields[field]["tables"]:
        check_equal_sides(table["upper_bounds"], field)
        group_count = len(table["upper_bounds"]) + 1
        numbers = np.arange(table["first_id"], table["first_id"] + group_count)
        result[numbers] = numbers[::-1]
    return result


def build_side_table(vocabulary):
    """A becomes B, B becomes A."""
    result = np.arange(vocabulary.id_count("side"), dtype=np.uint8)
    ask = vocabulary.category_id("side", "A")
    bid = vocabulary.category_id("side", "B")
    result[ask] = bid
    result[bid] = ask
    return result


def mirror_tokens(tokens, vocabulary):
    """A copy of the tokens with up and down exchanged. tokens: [message, field], all the fields."""
    bid_name, ask_name = EXCHANGED_FIELDS
    if vocabulary.fields[bid_name]["tables"] != vocabulary.fields[ask_name]["tables"]:
        raise ValueError("The two best sizes do not have the same groups")
    result = np.array(tokens)
    side_column = FIELD_COLUMNS["side"]
    result[:, side_column] = build_side_table(vocabulary)[tokens[:, side_column]]
    for field in SIGNED_FIELDS:
        column = FIELD_COLUMNS[field]
        result[:, column] = build_sign_table(vocabulary, field)[tokens[:, column]]
    result[:, FIELD_COLUMNS[bid_name]] = tokens[:, FIELD_COLUMNS[ask_name]]
    result[:, FIELD_COLUMNS[ask_name]] = tokens[:, FIELD_COLUMNS[bid_name]]
    return result
