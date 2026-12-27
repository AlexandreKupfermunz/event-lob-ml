"""Writes the book files of the sessions of a training config."""

import datetime
import json
import time

import numpy as np

from src.calendars.contracts import MARKETS, fill_contracts, find_contract
from src.tokenizer.book_file import is_complete, write_book
from src.tokenizer.token_file import build_paths, open_session
from src.tokenizer.token_run import load_session
from src.tokenizer.vocabulary import load_vocabulary


def describe_session_files(config, session_name):
    """Folders of a session, as `load_session` wants them."""
    day = datetime.date.fromisoformat(session_name)
    contracts = {market: find_contract(market, day) for market in MARKETS}
    markets = [{"name": market, "symbol": contract, "merged_name": market.lower(),
                "state_dir": config["interim_dir"] + "/" + contract + "/book_state"}
               for market, contract in contracts.items()]
    return {"merged_dir": config["interim_dir"] + "/" + "_".join(contracts.values()) + "/merged",
            "markets": markets}


def write_session_book(config, session_name, root):
    """Writes one session if it is not done. Returns True if it was written."""
    tokens_dir = root / config["tokens_dir"]
    metadata_path = build_paths(fill_contracts(tokens_dir, session_name), session_name)["metadata"]
    merged_sha256 = json.loads(metadata_path.read_text(encoding="utf-8"))["merged_sha256"]
    folder = fill_contracts(root / config["books_dir"], session_name)
    if is_complete(folder, session_name, merged_sha256):
        return False
    vocabulary_path = root / config["vocabulary_path"]
    vocabulary = load_vocabulary(vocabulary_path)
    tokens, _ = open_session(tokens_dir, session_name, vocabulary_path)
    session = load_session(describe_session_files(config, session_name), session_name, root)
    write_book(folder, session_name, session, vocabulary.market_names.index(config["stream"]), np.asarray(tokens),
               vocabulary, merged_sha256)
    return True


def write_books(config, session_names, root):
    """Writes the sessions that are missing."""
    for number, session_name in enumerate(session_names):
        start_time = time.time()
        if write_session_book(config, session_name, root):
            text = "written in {:.0f} s".format(time.time() - start_time)
        else:
            text = "already done"
        print("  {} ({} of {}): {}".format(session_name, number + 1, len(session_names), text), flush=True)
