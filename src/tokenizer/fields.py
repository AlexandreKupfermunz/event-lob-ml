"""The fields of a token: their order in the files and their role in the model."""

# Numbers with the same meaning in every field.
PAD_ID = 0                 # empty place, when a sequence is too short
NONE_ID = 1                # the message has no value for this field
FIRST_VALUE_ID = 2

TARGET = "target"          # the model reads it and predicts it
DETAIL = "detail"          # belongs to the message: the model reads it, but does not predict it
CONTEXT = "context"        # book after the message, and time of day

SESSION_START = "[SESSION_START]"
# [GAP] and [ROLL] have a number, but the prototype week does not use them.
SPECIAL_ACTIONS = [SESSION_START, "[GAP]", "[ROLL]"]

# Fields with a short list of values.
CATEGORIES = {
    "action": SPECIAL_ACTIONS + ["A", "C", "M", "T", "F", "N"],
    "side": ["A", "B"],
    "size_change": ["smaller", "same", "larger"],
    "is_last_in_event": ["no", "yes"],
}

# Order of the columns in the token files.
FIELD_ROLES = {
    "market": TARGET,
    "action": TARGET,
    "side": TARGET,
    "distance": TARGET,
    "new_distance": TARGET,
    "size": TARGET,
    "gap_ns": TARGET,              # used by the NQ + ES models
    "market_gap_ns": TARGET,       # used by the models of one market. Never both in one model
    "order_age_ns": DETAIL,
    "orders_ahead": DETAIL,
    "size_change": DETAIL,
    "is_last_in_event": DETAIL,
    "spread": CONTEXT,
    "best_bid_size": CONTEXT,
    "best_ask_size": CONTEXT,
    "imbalance": CONTEXT,
    "mid_move": CONTEXT,
    "minute_of_session": CONTEXT,
}
FIELD_NAMES = list(FIELD_ROLES)
FIELD_COLUMNS = {name: column for column, name in enumerate(FIELD_NAMES)}
