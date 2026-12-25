"""Fits the vocabulary on the training sessions, then writes the tokens of every session."""

import datetime

import numpy as np

from src.calendars.cme_sessions import build_session
from src.events.merged_file import verify_state_files
from src.ingestion.databento_download import compute_sha256
from src.tokenizer.fields import FIELD_COLUMNS, FIELD_NAMES
from src.tokenizer.raw_fields import iterate_fields
from src.tokenizer.session_data import SessionData
from src.tokenizer.token_file import add_start_time, create_tokens, write_session
from src.tokenizer.vocabulary import VocabularyBuilder, vocabulary_fingerprint


def load_session(config, session_name, root):
    """Opens one session. Its book states must be those of the merge."""
    merged_path = root / config["merged_dir"] / (session_name + ".parquet")
    state_paths = []
    paths_by_name = {}
    for market in config["markets"]:
        path = root / market["state_dir"] / (session_name + ".parquet")
        state_paths.append(path)
        paths_by_name[market["merged_name"]] = path
    verify_state_files(merged_path, paths_by_name)
    session = build_session(datetime.date.fromisoformat(session_name))
    symbols = [market["symbol"] for market in config["markets"]]
    merged_names = [market["merged_name"] for market in config["markets"]]
    return SessionData(merged_path, state_paths, symbols, merged_names, session.open_ns)


def count_session(builder, config, session_name, root):
    """Adds one training session to the counts of a vocabulary."""
    session = load_session(config, session_name, root)
    builder.add_messages(session.market)
    for field, values in iterate_fields(session):
        builder.add_field(field, values, session.market)


def fit_vocabulary(config, root):
    """Reads the training sessions only."""
    builder = VocabularyBuilder(config)
    for session_name in config["training_sessions"]:
        count_session(builder, config, session_name, root)
    return builder.build()


def encode_session(session, vocabulary):
    """Tokens of one session, with [SESSION_START]."""
    tokens = create_tokens(session.row_count, vocabulary)
    done = set()
    for field, values in iterate_fields(session):
        tokens[1:, FIELD_COLUMNS[field]] = vocabulary.encode(field, values, session.market)
        done.add(field)
    if done != set(FIELD_NAMES):
        raise ValueError("A field was not computed")
    return tokens


def count_ids(tokens, market, vocabulary):
    """Uses of each number: field -> array [market, number]. The special tokens are not counted."""
    counts = {}
    for field in FIELD_NAMES:
        id_count = vocabulary.id_count(field)
        ids = tokens[1:, FIELD_COLUMNS[field]].astype(np.int64)
        both = np.bincount(market * id_count + ids, minlength=len(vocabulary.market_names) * id_count)
        counts[field] = both.reshape(len(vocabulary.market_names), id_count)
    return counts


def write_session_tokens(config, session_name, vocabulary, root):
    """Computes and writes one session. Returns the uses of each number."""
    session = load_session(config, session_name, root)
    tokens = encode_session(session, vocabulary)
    metadata = {
        "session_date": session_name,
        "version": vocabulary.content["version"],
        "vocabulary_sha256": vocabulary_fingerprint(root / config["vocabulary_path"]),
        "merged_sha256": compute_sha256(session.merged_path),
    }
    times = add_start_time(session.read("ts_recv_ns"))
    write_session(root / config["output_dir"], session_name, tokens, times, metadata)
    return count_ids(tokens, session.market.astype(np.int64), vocabulary)
