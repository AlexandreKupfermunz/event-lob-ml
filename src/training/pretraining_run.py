"""Pre-training of the transformer on the next message.

`last.pt`  everything needed to go on after a stop.
`best.pt`  the weights with the lowest validation loss, and its measures.
There is a save at each measure, and also every `steps_between_saves` steps if the config has this setting.
The blocks of a pass depend only on the seed and on the number of the
pass, so a training that was stopped sees the same blocks as one that was not.
"""

import pathlib
import time

import numpy as np
import torch

from src.evaluation.token_loss import FIRST_OF_EVENT
from src.models.event_transformer import EventTransformer, ModelSettings, count_parameters
from src.tokenizer.book_file import COLUMN_COUNT, SessionBook
from src.tokenizer.token_file import open_session
from src.tokenizer.vocabulary import load_vocabulary
from src.training.blocks import draw_training_blocks
from src.training.device import use_precision
from src.training.message_validation import NATS_TO_BITS, ValidationDay
from src.training.optimizer import build_optimizer, find_learning_rate, learn_from_loss
from src.training.sequences import cut_sequences, field_sizes, split_questions
from src.training.stop_rule import StopRule
from src.training.stream_fields import list_input_fields, list_target_fields
from src.training.stream_rows import StreamRows
from src.training.validation_sample import ValidationSample

LAST_FILE = "last.pt"
BEST_FILE = "best.pt"
MEASURES_PER_PASS = 2                  # if the config does not say it
STEPS_BETWEEN_PRINTS = 200
# Settings that do not change the training: they can be different after a stop.
FREE_SETTINGS = ["report_path", "checkpoint_dir", "sizes", "references_path", "memory_check",
                 "success_gain_bits", "size_gain_bits", "best_reference", "steps_between_saves",
                 "passes_choice", "book_choice", "interim_dir"]


class MessageSession:
    """Tokens of one session and the rows of the stream. `book` is None if the config has no `books_dir`."""

    def __init__(self, config, session_name, project_root):
        vocabulary_path = project_root / config["vocabulary_path"]
        self.vocabulary = load_vocabulary(vocabulary_path)
        self.tokens, self.times = open_session(project_root / config["tokens_dir"], session_name, vocabulary_path)
        self.rows = StreamRows(self.tokens, self.vocabulary, config["stream"])
        self.book = None
        if "books_dir" in config:
            self.book = SessionBook(project_root / config["books_dir"], session_name, config["stream"],
                                    len(self.tokens))


def find_size(config, size_name):
    """Settings of one size of the model."""
    for size in config["sizes"]:
        if size["name"] == size_name:
            return size
    raise ValueError("Unknown size: " + size_name)


def build_model(config, size, vocabulary):
    """A new model. Same seed = same first weights."""
    torch.manual_seed(config["seed"])
    book_columns = 0
    if "books_dir" in config:
        book_columns = COLUMN_COUNT
    settings = ModelSettings(size["width"], size["layers"], size["heads"], config["context"], config["chained_heads"],
                             book_columns)
    return EventTransformer(settings, field_sizes(vocabulary, list_input_fields(config["stream"])),
                            field_sizes(vocabulary, list_target_fields(config["stream"])))


def describe_run(config, size):
    """Everything that defines the training. A save of another training is refused."""
    description = {name: value for name, value in config.items() if name not in FREE_SETTINGS}
    description["size"] = size
    return description


def save_file(content, path):
    """The name is temporary until the file is complete: a stop never leaves half a file."""
    temporary_path = pathlib.Path(str(path) + ".partial")
    torch.save(content, temporary_path)
    temporary_path.replace(path)


def load_file(path):
    """Reads a save on the CPU."""
    return torch.load(path, map_location="cpu", weights_only=True)


def learn_from_blocks(model, optimizer, sessions, blocks, config, learning_rate, device):
    """One step on a batch of blocks (session, start). Returns the loss of a message, in nats, still on the GPU."""
    sequences = [cut_sequences(sessions[session].tokens, sessions[session].rows, np.array([start]),
                               config["context"], sessions[session].book) for session, start in blocks]
    inputs, targets = split_questions(np.concatenate(sequences), config["stream"], device)
    with use_precision(device, config["precision"]):
        losses = model(inputs, targets)
    loss = losses.sum(dim=2).mean()
    learn_from_loss(model, optimizer, loss, learning_rate, config["largest_gradient"])
    return loss.detach()


def open_validation(config, project_root):
    """A sample of several days (`validation_days`), or every message of one day (`validation`)."""
    if "validation_days" in config:
        sessions = ((name, MessageSession(config, name, project_root)) for name in config["validation_days"])
        return ValidationSample(config, sessions, config["stream"])
    session = MessageSession(config, config["validation"], project_root)
    return ValidationDay(config, session, config["validation"], config["stream"])


class Pretraining:
    """The training of one size of the model."""

    def __init__(self, config, size_name, project_root, device):
        self.config = config
        self.device = device
        self.size = find_size(config, size_name)
        self.folder = project_root / config["checkpoint_dir"] / size_name
        self.sessions = [MessageSession(config, name, project_root) for name in config["training"]]
        self.validation_day = open_validation(config, project_root)
        self.model = build_model(config, self.size, self.sessions[0].vocabulary).to(device)
        self.optimizer = build_optimizer(self.model, config["learning_rate"], config["weight_decay"])
        self.measures_per_pass = config.get("measures_per_pass", MEASURES_PER_PASS)
        self.steps_between_saves = config.get("steps_between_saves")
        self.stop_rule = StopRule(config["smallest_gain_bits"], config["patience_passes"] * self.measures_per_pass)
        self.pass_number = 0
        self.next_step_of_pass = 0
        self.steps_of_pass = 0
        self.step = 0
        self.history = []
        self.is_finished = False
        # Since the last measure. They are saved too, so a stop does not change the history.
        self.training_losses = []
        self.training_seconds = 0.0

    def restore(self):
        """Goes on from the last save. Returns False if there is none."""
        path = self.folder / LAST_FILE
        if not path.exists():
            return False
        saved = load_file(path)
        if saved["description"] != describe_run(self.config, self.size):
            raise ValueError("This folder has a training with other settings: " + str(self.folder))
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.stop_rule.restore(saved["stop_rule"])
        for name in ["pass_number", "next_step_of_pass", "step", "history", "is_finished"]:
            setattr(self, name, saved[name])
        self.training_losses = saved.get("training_losses", [])         # not in the saves of phase 8
        self.training_seconds = saved.get("training_seconds", 0.0)
        return True

    def _save_last(self):
        """Saves everything needed to go on."""
        save_file({
            "description": describe_run(self.config, self.size), "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "stop_rule": self.stop_rule.read_state(),
            "pass_number": self.pass_number, "next_step_of_pass": self.next_step_of_pass, "step": self.step,
            "history": self.history, "is_finished": self.is_finished,
            "training_losses": self.training_losses, "training_seconds": self.training_seconds,
        }, self.folder / LAST_FILE)

    def _save_best(self, table, past_loss):
        """Saves the weights and their measures."""
        save_file({
            "description": describe_run(self.config, self.size), "model": self.model.state_dict(),
            "step": self.step, "parameter_count": count_parameters(self.model),
            "counts": torch.from_numpy(table.counts), "sums": torch.from_numpy(table.sums),
            "past_counts": torch.from_numpy(past_loss.counts), "past_sums": torch.from_numpy(past_loss.sums),
        }, self.folder / BEST_FILE)

    def _train_step(self, blocks, progress):
        """Learns from one batch. Returns the loss of a message, in nats, still on the GPU."""
        learning_rate = find_learning_rate(self.config, self.step, progress)
        loss = learn_from_blocks(self.model, self.optimizer, self.sessions, blocks, self.config, learning_rate,
                                 self.device)
        self.step = self.step + 1
        return loss

    def _measure(self):
        """Validation, and one line on the screen."""
        start_time = time.time()
        table, past_loss = self.validation_day.measure(self.model, self.device, self.config["precision"])
        loss = table.total()
        is_best = self.stop_rule.add(loss)
        self.history.append({
            "passes": self.pass_number + self.next_step_of_pass / self.steps_of_pass, "step": self.step,
            "training_bits": float(np.mean(self.training_losses)), "validation_bits": loss,
            "validation_first_bits": table.total(messages=FIRST_OF_EVENT), "is_best": is_best,
            "training_seconds": self.training_seconds, "validation_seconds": time.time() - start_time,
        })
        if is_best:
            self._save_best(table, past_loss)
        mark = ""
        if is_best:
            mark = "  best"
        print("  pass {:4.1f}  training {:.3f}  validation {:.3f}  first of event {:.3f}  ({:.0f} s){}".format(
            self.history[-1]["passes"], self.history[-1]["training_bits"], loss,
            self.history[-1]["validation_first_bits"],
            self.history[-1]["training_seconds"] + self.history[-1]["validation_seconds"], mark), flush=True)
        self.training_losses = []
        self.training_seconds = 0.0

    def _read_losses(self, waiting_losses):
        """Reads a group of losses, in bits. Reading stops the GPU, so it is not done at each step."""
        if len(waiting_losses) == 0:
            return
        self.training_losses += (torch.stack(waiting_losses).cpu().double() * NATS_TO_BITS).tolist()
        if not np.isfinite(self.training_losses[-1]):
            raise RuntimeError("The loss is not a number any more. The last save is still good.")
        print("\r  step {:,}  loss {:.3f}   ".format(
            self.step, np.mean(self.training_losses[-STEPS_BETWEEN_PRINTS:])), end="", flush=True)

    def _must_save(self):
        """True every `steps_between_saves` steps."""
        return self.steps_between_saves is not None and self.step % self.steps_between_saves == 0

    def _run_steps(self, blocks, last_step):
        """Trains until a step of the pass, with a save from time to time."""
        batch_size = self.config["sequences_per_step"]
        waiting_losses = []
        start_time = time.time()
        while self.next_step_of_pass < last_step:
            first = self.next_step_of_pass * batch_size
            progress = (self.pass_number + self.next_step_of_pass / self.steps_of_pass) / self.config["most_passes"]
            waiting_losses.append(self._train_step(blocks[first:first + batch_size], progress))
            self.next_step_of_pass = self.next_step_of_pass + 1
            must_save = self._must_save() and self.next_step_of_pass < last_step      # a measure saves too
            if len(waiting_losses) == STEPS_BETWEEN_PRINTS or must_save:
                self._read_losses(waiting_losses)
                waiting_losses = []
            if must_save:
                self.training_seconds += time.time() - start_time
                self._save_last()
                start_time = time.time()
        self._read_losses(waiting_losses)
        self.training_seconds += time.time() - start_time
        print("\r", end="")

    def _next_measure(self):
        """Step of the next validation, inside the pass."""
        for place in range(1, self.measures_per_pass + 1):
            step = self.steps_of_pass * place // self.measures_per_pass
            if step > self.next_step_of_pass:
                return step
        return self.steps_of_pass

    def run(self):
        """Trains until the stop rule or the last pass."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model.train()
        while not self.is_finished:
            blocks = draw_training_blocks([len(session.rows) for session in self.sessions], self.config["context"],
                                          self.config["seed"], self.pass_number)
            # The blocks of a last batch that is not full are left out.
            self.steps_of_pass = len(blocks) // self.config["sequences_per_step"]
            self._run_steps(blocks, self._next_measure())
            self._measure()
            if self.next_step_of_pass == self.steps_of_pass:
                self.pass_number = self.pass_number + 1
                self.next_step_of_pass = 0
            self.is_finished = self.stop_rule.must_stop() or self.pass_number == self.config["most_passes"]
            self._save_last()
