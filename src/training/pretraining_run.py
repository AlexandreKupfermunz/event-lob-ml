"""Pre-training of the transformer on the next message, with a save every half pass.

`last.pt`  everything needed to go on after a stop.
`best.pt`  the weights with the lowest validation loss, and its measures.
A stop loses at most half a pass. The blocks of a pass depend only on the seed and on the number of the
pass, so a training that was stopped sees the same blocks as one that was not.
"""

import pathlib
import time

import numpy as np
import torch

from src.evaluation.token_loss import FIRST_OF_EVENT
from src.models.event_transformer import EventTransformer, ModelSettings, count_parameters
from src.tokenizer.token_file import open_session
from src.tokenizer.vocabulary import load_vocabulary
from src.training.blocks import draw_training_blocks
from src.training.device import use_precision
from src.training.message_validation import NATS_TO_BITS, ValidationDay
from src.training.optimizer import build_optimizer, find_learning_rate, learn_from_loss
from src.training.sequences import cut_sequences, field_sizes, split_questions
from src.training.stop_rule import StopRule
from src.training.stream_fields import find_stream_rows, list_input_fields, list_target_fields

LAST_FILE = "last.pt"
BEST_FILE = "best.pt"
MEASURES_PER_PASS = 2
STEPS_BETWEEN_PRINTS = 200
# Settings that do not change the training: they can be different after a stop.
FREE_SETTINGS = ["report_path", "checkpoint_dir", "sizes", "references_path", "memory_check",
                 "success_gain_bits", "size_gain_bits", "best_reference"]


class MessageSession:
    """Tokens of one session and the rows of the stream."""

    def __init__(self, config, session_name, project_root):
        vocabulary_path = project_root / config["vocabulary_path"]
        self.vocabulary = load_vocabulary(vocabulary_path)
        self.tokens, self.times = open_session(project_root / config["tokens_dir"], session_name, vocabulary_path)
        self.rows = find_stream_rows(self.tokens, self.vocabulary, config["stream"])


def find_size(config, size_name):
    """Settings of one size of the model."""
    for size in config["sizes"]:
        if size["name"] == size_name:
            return size
    raise ValueError("Unknown size: " + size_name)


def build_model(config, size, vocabulary):
    """A new model. Same seed = same first weights."""
    torch.manual_seed(config["seed"])
    settings = ModelSettings(size["width"], size["layers"], size["heads"], config["context"], config["chained_heads"])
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
                               config["context"]) for session, start in blocks]
    inputs, targets = split_questions(np.concatenate(sequences), config["stream"], device)
    with use_precision(device, config["precision"]):
        losses = model(inputs, targets)
    loss = losses.sum(dim=2).mean()
    learn_from_loss(model, optimizer, loss, learning_rate, config["largest_gradient"])
    return loss.detach()


class Pretraining:
    """The training of one size of the model."""

    def __init__(self, config, size_name, project_root, device):
        self.config = config
        self.device = device
        self.size = find_size(config, size_name)
        self.folder = project_root / config["checkpoint_dir"] / size_name
        self.sessions = [MessageSession(config, name, project_root) for name in config["training"]]
        validation_session = MessageSession(config, config["validation"], project_root)
        self.validation_day = ValidationDay(config, validation_session, config["validation"], config["stream"])
        self.model = build_model(config, self.size, validation_session.vocabulary).to(device)
        self.optimizer = build_optimizer(self.model, config["learning_rate"], config["weight_decay"])
        self.stop_rule = StopRule(config["smallest_gain_bits"], config["patience_passes"] * MEASURES_PER_PASS)
        self.pass_number = 0
        self.next_step_of_pass = 0
        self.steps_of_pass = 0
        self.step = 0
        self.history = []
        self.is_finished = False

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
        return True

    def _save_last(self):
        """Saves everything needed to go on."""
        save_file({
            "description": describe_run(self.config, self.size), "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "stop_rule": self.stop_rule.read_state(),
            "pass_number": self.pass_number, "next_step_of_pass": self.next_step_of_pass, "step": self.step,
            "history": self.history, "is_finished": self.is_finished,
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

    def _measure(self, training_losses, start_time):
        """Validation, saves, and one line on the screen."""
        training_seconds = time.time() - start_time
        table, past_loss = self.validation_day.measure(self.model, self.device, self.config["precision"])
        loss = table.total()
        is_best = self.stop_rule.add(loss)
        self.history.append({
            "passes": self.pass_number + self.next_step_of_pass / self.steps_of_pass, "step": self.step,
            "training_bits": float(np.mean(training_losses)), "validation_bits": loss,
            "validation_first_bits": table.total(messages=FIRST_OF_EVENT), "is_best": is_best,
            "training_seconds": training_seconds, "validation_seconds": time.time() - start_time - training_seconds,
        })
        if is_best:
            self._save_best(table, past_loss)
        mark = ""
        if is_best:
            mark = "  best"
        print("  pass {:4.1f}  training {:.3f}  validation {:.3f}  first of event {:.3f}  ({:.0f} s){}".format(
            self.history[-1]["passes"], self.history[-1]["training_bits"], loss,
            self.history[-1]["validation_first_bits"], time.time() - start_time, mark), flush=True)

    def _run_steps(self, blocks, last_step):
        """Trains until a step of the pass. Returns the losses, in bits."""
        batch_size = self.config["sequences_per_step"]
        waiting_losses = []
        losses = []
        while self.next_step_of_pass < last_step:
            first = self.next_step_of_pass * batch_size
            progress = (self.pass_number + self.next_step_of_pass / self.steps_of_pass) / self.config["most_passes"]
            waiting_losses.append(self._train_step(blocks[first:first + batch_size], progress))
            self.next_step_of_pass = self.next_step_of_pass + 1
            # Reading a loss stops the GPU, so they are read by groups.
            if len(waiting_losses) == STEPS_BETWEEN_PRINTS or self.next_step_of_pass == last_step:
                losses += (torch.stack(waiting_losses).cpu().double() * NATS_TO_BITS).tolist()
                waiting_losses = []
                if not np.isfinite(losses[-1]):
                    raise RuntimeError("The loss is not a number any more. The last save is still good.")
                print("\r  step {:,}  loss {:.3f}   ".format(self.step, np.mean(losses[-STEPS_BETWEEN_PRINTS:])),
                      end="", flush=True)
        print("\r", end="")
        return losses

    def run(self):
        """Trains until the stop rule or the last pass."""
        self.folder.mkdir(parents=True, exist_ok=True)
        batch_size = self.config["sequences_per_step"]
        self.model.train()
        while not self.is_finished:
            blocks = draw_training_blocks([len(session.rows) for session in self.sessions], self.config["context"],
                                          self.config["seed"], self.pass_number)
            # The blocks of a last batch that is not full are left out.
            self.steps_of_pass = len(blocks) // batch_size
            middle = self.steps_of_pass // 2
            if self.next_step_of_pass < middle:
                last_step = middle
            else:
                last_step = self.steps_of_pass
            start_time = time.time()
            losses = self._run_steps(blocks, last_step)
            self._measure(losses, start_time)
            if self.next_step_of_pass == self.steps_of_pass:
                self.pass_number = self.pass_number + 1
                self.next_step_of_pass = 0
            self.is_finished = self.stop_rule.must_stop() or self.pass_number == self.config["most_passes"]
            self._save_last()
