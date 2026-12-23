"""Counts the references of phase 8 on the training days, and measures them on other days."""

import datetime

import numpy as np

from src.eda.day_windows import build_day_windows, build_window_names, label_times
from src.evaluation.token_loss import LossTable, find_event_starts
from src.models.count_tables import NOW, PREVIOUS, CountModel
from src.tokenizer.fields import FIELD_COLUMNS, FIRST_VALUE_ID
from src.tokenizer.token_file import open_session
from src.tokenizer.vocabulary import load_vocabulary
from src.training.stream_fields import MERGED, find_stream_rows, list_target_fields, time_field

CHUNK_MESSAGES = 1_000_000


def read_key(text, stream_name):
    """"previous.time" gives (PREVIOUS, "market_gap_ns") for one market alone."""
    source, field = text.split(".")
    if source not in (NOW, PREVIOUS):
        raise ValueError("Unknown key: " + text)
    if field == "time":
        field = time_field(stream_name)
    return source, field


def build_levels(model_config, stream_name):
    """Levels of every field of the stream.

    The market of the message to predict is always known for the other fields: size 1 of NQ and size 1
    of ES have different numbers. In the merged stream, the market has its own loss.
    """
    levels_by_field = {}
    for field in list_target_fields(stream_name):
        if field == time_field(stream_name):
            config_name = "time"
        else:
            config_name = field
        levels = []
        for texts in model_config[config_name]:
            keys = [read_key(text, stream_name) for text in texts]
            if stream_name == MERGED and field != "market":
                keys.insert(0, (NOW, "market"))
            levels.append(keys)
        levels_by_field[field] = levels
    return levels_by_field


class StreamSession:
    """One stream of one session, read by pieces of (message before, message to predict)."""

    def __init__(self, config, session_name, stream_name, project_root):
        vocabulary_path = project_root / config["vocabulary_path"]
        self.vocabulary = load_vocabulary(vocabulary_path)
        self.tokens, self.times = open_session(project_root / config["tokens_dir"], session_name, vocabulary_path)
        self.rows = find_stream_rows(self.tokens, self.vocabulary, stream_name)
        self.windows = build_day_windows(datetime.date.fromisoformat(session_name), config["windows"])

    def iterate_pairs(self):
        """Yields (message before, message to predict, rows to predict). [SESSION_START] is never predicted."""
        for start in range(1, len(self.rows), CHUNK_MESSAGES):
            rows = self.rows[start - 1:start + CHUNK_MESSAGES]
            # The rows are sorted: reading the block then choosing is faster than jumping in the file.
            block = np.asarray(self.tokens[rows[0]:rows[-1] + 1])
            messages = block[rows - rows[0]]
            yield messages[:-1], messages[1:], rows[1:]


def count_references(config, stream_name, project_root):
    """Counts all the references on the training days. Returns {name: model}."""
    vocabulary = load_vocabulary(project_root / config["vocabulary_path"])
    models = {}
    for model_config in config["models"]:
        levels = build_levels(model_config["fields"], stream_name)
        models[model_config["name"]] = CountModel(levels, vocabulary, config["strength"])
    for session_name in config["training"]:
        session = StreamSession(config, session_name, stream_name, project_root)
        for previous, now, _ in session.iterate_pairs():
            for model in models.values():
                model.add(previous, now)
    for model in models.values():
        model.finish()
    return models


def measure_references(config, models, session_name, stream_name, project_root):
    """Losses of the references on one session. Returns {name: LossTable}."""
    session = StreamSession(config, session_name, stream_name, project_root)
    is_event_start = find_event_starts(session.tokens, session.vocabulary)
    window_names = build_window_names(config["windows"])
    losses = {}
    for name, model in models.items():
        losses[name] = LossTable(model.field_names, session.vocabulary.market_names, window_names)
    for previous, now, rows in session.iterate_pairs():
        markets = now[:, FIELD_COLUMNS["market"]].astype(np.int64) - FIRST_VALUE_ID
        windows = label_times(np.asarray(session.times[rows[0]:rows[-1] + 1])[rows - rows[0]], session.windows)
        for name, model in models.items():
            losses[name].add(model.message_bits(previous, now), markets, windows, is_event_start[rows])
    return losses
