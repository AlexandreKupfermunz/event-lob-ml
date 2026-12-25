"""State vector of the frozen transformer at each decision (phase 9).

Example: a decision at 10:00:00. The last NQ message received at or before 10:00:00 is message 5,000.
The transformer reads messages 2,953 to 5,000 (2,048 messages). Its state after message 5,000 is the
vector of this decision: 256 numbers. Message 5,001 is never read.
"""

import time

import numpy as np
import pyarrow.parquet as pq
import torch

from src.calendars.contracts import fill_contracts
from src.ingestion.databento_download import compute_sha256
from src.tokenizer.fields import FIELD_COLUMNS
from src.tokenizer.mirror import mirror_tokens
from src.tokenizer.vocabulary import load_vocabulary, vocabulary_fingerprint
from src.training.decision_rows import keep_training_decisions
from src.training.device import use_precision
from src.training.pretraining_run import MessageSession, build_model, load_file
from src.training.stream_fields import list_input_fields
from src.training.vector_file import MIRROR, NORMAL, build_vector_paths, is_complete, write_vectors

BATCHES_BETWEEN_PRINTS = 200


def load_decision_times(path, seconds_between_decisions=1):
    """Times of the decisions of a session, whatever the horizon and the width."""
    times = np.unique(pq.read_table(path, columns=["decision_ts_ns"])["decision_ts_ns"].to_numpy())
    return times[keep_training_decisions(times, seconds_between_decisions)]


def find_last_messages(message_times, decision_times, context_length):
    """Place of the last message received at or before each decision."""
    if np.any(np.diff(message_times) < 0):
        raise ValueError("The messages are not sorted by time")
    last_messages = np.searchsorted(message_times, decision_times, side="right") - 1
    if last_messages.min() + 1 < context_length:
        raise ValueError("A decision has less than one context of past")
    return last_messages


def load_frozen_model(model_config, vocabulary, project_root):
    """The model of a save. With `untrained_seed`, the same model with its first random weights."""
    saved = load_file(project_root / model_config["checkpoint"])
    settings = dict(saved["description"])
    if "untrained_seed" in model_config:
        settings["seed"] = model_config["untrained_seed"]
        model = build_model(settings, settings["size"], vocabulary)
    else:
        model = build_model(settings, settings["size"], vocabulary)
        model.load_state_dict(saved["model"])
    return model.eval(), settings


def compute_vectors(model, messages, last_messages, settings, device):
    """messages: [message, input field]. Returns one vector per decision.

    Two decisions with the same last message have the same vector: it is computed once.
    """
    wanted, places = np.unique(last_messages, return_inverse=True)
    past = np.arange(-settings["context"] + 1, 1)
    vectors = np.empty((len(wanted), model.settings.width), dtype=np.float32)
    start_time = time.time()
    batch_size = settings["sequences_per_step"]
    for first in range(0, len(wanted), batch_size):
        rows = wanted[first:first + batch_size, np.newaxis] + past
        inputs = torch.from_numpy(messages[rows].astype(np.int32)).to(device)
        with torch.no_grad(), use_precision(device, settings["precision"]):
            states = model.read_messages(inputs)[:, -1]
        vectors[first:first + batch_size] = states.float().cpu().numpy()
        if (first // batch_size) % BATCHES_BETWEEN_PRINTS == 0:
            print("\r  {:.0%}, {:.0f} seconds   ".format(first / len(wanted), time.time() - start_time),
                  end="", flush=True)
    print("\r", end="")
    if not np.all(np.isfinite(vectors)):
        raise RuntimeError("A vector contains a value that is not a number")
    return vectors[places]


class VectorExtraction:
    """All the sessions of one model."""

    def __init__(self, config, model_config, project_root, device):
        self.config = config
        self.model_config = model_config
        self.project_root = project_root
        self.device = device
        self.vocabulary_path = project_root / config["vocabulary_path"]
        self.vocabulary = load_vocabulary(self.vocabulary_path)
        self.model, self.settings = load_frozen_model(model_config, self.vocabulary, project_root)
        self.model.to(device)
        self.checkpoint_sha256 = compute_sha256(project_root / model_config["checkpoint"])

    def _describe(self, session_name, kind):
        """Everything that defines the vectors of a file."""
        description = {
            "model": self.model_config, "checkpoint_sha256": self.checkpoint_sha256,
            "vocabulary_sha256": vocabulary_fingerprint(self.vocabulary_path), "session": session_name,
            "kind": kind, "stream": self.settings["stream"], "context": self.settings["context"],
            "precision": self.settings["precision"], "labels_dir": self.config["labels_dir"],
        }
        if self._find_spacing(session_name) > 1:
            description["seconds_between_decisions"] = self._find_spacing(session_name)
        return description

    def _load_messages(self, session_name):
        """Returns (tokens of the stream, their times), in memory."""
        session = MessageSession({**self.settings, "vocabulary_path": self.config["vocabulary_path"],
                                  "tokens_dir": self.config["tokens_dir"]}, session_name, self.project_root)
        rows = session.rows.read_all()
        return np.asarray(session.tokens)[rows], np.asarray(session.times)[rows]

    def _find_spacing(self, session_name):
        """A training day (the only ones with a mirror) can have one vector every N seconds."""
        if session_name in self.model_config["mirror_sessions"]:
            return self.config.get("seconds_between_training_decisions", 1)
        return 1

    def _list_kinds(self, session_name):
        """The mirror is only needed for the training days."""
        if session_name in self.model_config["mirror_sessions"]:
            return [NORMAL, MIRROR]
        return [NORMAL]

    def run_session(self, session_name):
        """Writes the vectors of one session. What is already written is not computed again."""
        waiting = []
        for kind in self._list_kinds(session_name):
            paths = build_vector_paths(self.project_root / self.config["vectors_dir"], self.model_config["name"],
                                       session_name, kind)
            if is_complete(paths, self._describe(session_name, kind)):
                print(self.model_config["name"], session_name, kind, "already done", flush=True)
            else:
                waiting.append((kind, paths))
        if len(waiting) == 0:
            return
        tokens, times = self._load_messages(session_name)
        labels_dir = fill_contracts(self.config["labels_dir"], session_name)
        labels_path = self.project_root / labels_dir / (session_name + ".parquet")
        decision_times = load_decision_times(labels_path, self._find_spacing(session_name))
        last_messages = find_last_messages(times, decision_times, self.settings["context"])
        columns = [FIELD_COLUMNS[name] for name in list_input_fields(self.settings["stream"])]
        for kind, paths in waiting:
            start_time = time.time()
            if kind == MIRROR:
                messages = mirror_tokens(tokens, self.vocabulary)[:, columns]
            else:
                messages = tokens[:, columns]
            vectors = compute_vectors(self.model, messages, last_messages, self.settings, self.device)
            write_vectors(paths, vectors, decision_times, self._describe(session_name, kind))
            print("{} {} {}: {:,} decisions, {:.0f} seconds".format(
                self.model_config["name"], session_name, kind, len(vectors), time.time() - start_time), flush=True)

    def run(self):
        """All the sessions of the model."""
        for session_name in self.model_config["sessions"]:
            self.run_session(session_name)
