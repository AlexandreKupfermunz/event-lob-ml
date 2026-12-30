"""Fine-tuning of the transformer on the barriers (phase 9), with a save every quarter of a pass.

`last.pt`             everything needed to go on after a stop.
`best_<horizon>s.pt`  the weights with the lowest validation loss at this horizon.
The test day is opened only at the end, by the kept weights.
"""

import time

import numpy as np
import torch
import torch.nn.functional as functional

from src.models.decision_transformer import DecisionTransformer
from src.tokenizer.fields import FIELD_COLUMNS
from src.tokenizer.mirror import mirror_tokens
from src.tokenizer.vocabulary import load_vocabulary
from src.training.decision_day import DecisionDay, draw_examples, fit_scalers, scale_features
from src.training.device import use_precision
from src.training.optimizer import build_optimizer, find_learning_rate
from src.training.pretraining_run import MessageSession, build_model, load_file, save_file
from src.training.sequences import cut_sequences
from src.training.state_vectors import find_last_messages
from src.training.stop_rule import StopRule
from src.training.stream_fields import list_input_fields

LAST_FILE = "last.pt"
MEASURES_PER_PASS = 4
STEPS_BETWEEN_PRINTS = 20
SMALLEST_PROBABILITY = 1e-12
RANDOM_START = "random"
PRETRAINED_START = "pretrained"
# Settings that do not change the training.
FREE_SETTINGS = ["models", "rounds", "report"]


class DayMessages:
    """The last messages before each decision of a session. They are read in the file when they are needed."""

    def __init__(self, settings, session_name, decision_times, with_mirror, root):
        self.session = MessageSession(settings, session_name, root)
        self.columns = [FIELD_COLUMNS[name] for name in list_input_fields(settings["stream"])]
        times = np.asarray(self.session.times)[self.session.rows.read_all()]
        self.last_messages = find_last_messages(times, decision_times, settings["context"])
        self.with_mirror = with_mirror
        self.context_length = settings["context"]

    def read(self, decisions, is_mirrored):
        """[decision, message, field]. is_mirrored = 1: up and down exchanged."""
        if is_mirrored == 1 and not self.with_mirror:
            raise ValueError("Only the training days are mirrored")
        starts = self.last_messages[decisions] - self.context_length + 1
        # cut_sequences gives one message more than the context, for the next-message question.
        sequences = cut_sequences(self.session.tokens, self.session.rows, starts, self.context_length - 1)
        if is_mirrored == 1:
            shape = sequences.shape
            sequences = mirror_tokens(sequences.reshape(-1, shape[2]), self.session.vocabulary).reshape(shape)
        return sequences[:, :, self.columns]


def class_losses(probabilities, classes):
    """Mean log loss of each horizon. probabilities: [decision, horizon, class]."""
    chosen = np.take_along_axis(probabilities, classes[:, :, np.newaxis], axis=2)[:, :, 0]
    return -np.log(np.maximum(chosen, SMALLEST_PROBABILITY)).mean(axis=0)


class FineTuning:
    """One model (fine-tuned or control) on one round."""

    def __init__(self, config, model_config, round_config, root, device):
        self.config = config
        self.model_config = model_config
        self.round_config = round_config
        self.root = root
        self.device = device
        self.horizons = config["horizons"]
        self.name = self._build_name()
        self.folder = root / config["checkpoint_dir"] / self.name
        saved = load_file(root / round_config["checkpoint"])
        self.settings = {**saved["description"], "vocabulary_path": config["vocabulary_path"],
                         "tokens_dir": config["tokens_dir"]}
        self.days = [DecisionDay(config, round_config, name, root) for name in round_config["training"]]
        self.scalers = fit_scalers(self.days)
        self.model = self._build_model(saved["model"]).to(device)
        self.optimizer = self._build_optimizer()
        self.measures_per_pass = config.get("measures_per_pass", MEASURES_PER_PASS)
        patience = int(config["patience_passes"] * self.measures_per_pass)
        self.stop_rules = {horizon: StopRule(0.0, patience) for horizon in self.horizons}
        self.pass_number = 0
        self.next_step_of_pass = 0
        self.steps_of_pass = 0
        self.step = 0
        self.history = []
        self.is_finished = False

    def _build_name(self):
        """Name of the folder and of the files."""
        return self.model_config["name"] + "_round" + self.round_config["name"]

    def _build_model(self, saved_weights):
        """Pre-trained or random transformer, with new answers."""
        vocabulary = load_vocabulary(self.root / self.config["vocabulary_path"])
        reader = build_model({**self.settings, "seed": self.config["seed"]}, self.settings["size"], vocabulary)
        if self.model_config["start"] == PRETRAINED_START:
            reader.load_state_dict(saved_weights)
        elif self.model_config["start"] != RANDOM_START:
            raise ValueError("Unknown start: " + self.model_config["start"])
        feature_count = self.days[0].features[self.horizons[0]].shape[1]
        return DecisionTransformer(reader, self.horizons, feature_count)

    def _build_optimizer(self):
        """Two speeds: slow for the transformer, faster for the new answers."""
        optimizer = build_optimizer(self.model, self.config["answer_learning_rate"], self.config["weight_decay"])
        answer_weights = set()
        for module in self.model.list_answer_modules():
            answer_weights.update(id(weights) for weights in module.parameters())
        groups = []
        for group in optimizer.param_groups:
            fast = [weights for weights in group["params"] if id(weights) in answer_weights]
            slow = [weights for weights in group["params"] if id(weights) not in answer_weights]
            groups.append({"params": fast, "weight_decay": group["weight_decay"],
                           "highest_rate": self.config["answer_learning_rate"]})
            groups.append({"params": slow, "weight_decay": group["weight_decay"],
                           "highest_rate": self.model_config["transformer_learning_rate"]})
        return torch.optim.AdamW(groups, lr=self.config["answer_learning_rate"])

    def _describe(self):
        """Everything that defines the training."""
        description = {name: value for name, value in self.config.items() if name not in FREE_SETTINGS}
        return {**description, "model": self.model_config, "round": self.round_config}

    def restore(self):
        """Goes on from the last save. Returns False if there is none."""
        path = self.folder / LAST_FILE
        if not path.exists():
            return False
        saved = load_file(path)
        if saved["description"] != self._describe():
            raise ValueError("This folder has a training with other settings: " + str(self.folder))
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        for horizon in self.horizons:
            self.stop_rules[horizon].restore(saved["stop_rules"][horizon])
        for name in ["pass_number", "next_step_of_pass", "step", "history", "is_finished"]:
            setattr(self, name, saved[name])
        return True

    def _save_last(self):
        """Saves everything needed to go on."""
        save_file({
            "description": self._describe(), "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "stop_rules": {horizon: rule.read_state() for horizon, rule in self.stop_rules.items()},
            "pass_number": self.pass_number, "next_step_of_pass": self.next_step_of_pass, "step": self.step,
            "history": self.history, "is_finished": self.is_finished,
        }, self.folder / LAST_FILE)

    def _best_path(self, horizon):
        """File of the kept weights of one horizon."""
        return self.folder / ("best_" + str(horizon) + "s.pt")

    def _collect_messages(self, examples):
        """Messages of the examples of a batch, in the same order."""
        return np.stack([self.training_messages[day].read(np.array([decision]), is_mirrored)[0]
                         for day, is_mirrored, decision in examples])

    def _score(self, messages, features):
        """Scores of the model, from arrays."""
        return self.model(torch.from_numpy(messages.astype(np.int32)).to(self.device),
                          torch.from_numpy(features).to(self.device))

    def _train_step(self, examples, progress):
        """Learns from one batch. Returns the loss, still on the GPU."""
        return self._learn(self._compute_loss(examples), progress)

    def _compute_loss(self, examples):
        """Mean log loss of the answers of a batch."""
        messages = self._collect_messages(examples)
        features = np.stack([self.training_features[day][decision] for day, _, decision in examples])
        classes = np.stack([self.training_classes[day][decision] for day, _, decision in examples])
        # Mirror: up becomes down. The base features are the same for the two directions.
        classes = np.where(examples[:, 1:2] == 1, 2 - classes, classes)
        with use_precision(self.device, self.config["precision"]):
            scores = self._score(messages, features)
        return functional.cross_entropy(scores.flatten(0, 1), torch.from_numpy(classes).to(self.device).flatten())

    def _learn(self, loss, progress):
        """One step of the optimizer."""
        rate_settings = {"learning_rate": 1.0, "warm_up_steps": self.config["warm_up_steps"],
                         "last_learning_rate_share": self.config["last_learning_rate_share"]}
        share = find_learning_rate(rate_settings, self.step, progress)
        for group in self.optimizer.param_groups:
            group["lr"] = group["highest_rate"] * share
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["largest_gradient"])
        self.optimizer.step()
        self.step = self.step + 1
        return loss.detach()

    def _predict(self, messages, features):
        """Probabilities of every decision: [decision, horizon, class]. features: already scaled."""
        batch_size = self.config["decisions_per_step"]
        parts = []
        self.model.eval()
        for first in range(0, len(features), batch_size):
            decisions = np.arange(first, min(first + batch_size, len(features)))
            inputs = messages.read(decisions, 0)
            with torch.no_grad(), use_precision(self.device, self.config["precision"]):
                scores = self._score(inputs, features[decisions])
            parts.append(torch.softmax(scores, dim=2).cpu().numpy())
        self.model.train()
        return np.concatenate(parts).astype(np.float64)

    def _load_training(self):
        """Messages of the training days, normal and mirrored, and what is needed for the controls."""
        self.training_messages = []
        self.training_classes = []
        self.training_features = []
        for day in self.days:
            times = day.common_times()
            classes, features = day.take(times)
            self.training_messages.append(DayMessages(self.settings, day.session_name, times, True, self.root))
            self.training_classes.append(classes)
            self.training_features.append(scale_features(self.scalers, features))
        self._load_validation()

    def _load_validation(self):
        """A part of the decisions of the validation day."""
        validation = DecisionDay(self.config, self.round_config, self.round_config["validation"], self.root)
        times = validation.common_times()[::self.config["seconds_between_decisions"]]
        self.validation_classes, features = validation.take(times)
        self.validation_features = scale_features(self.scalers, features)
        self.validation_messages = DayMessages(self.settings, validation.session_name, times, False, self.root)

    def _measure(self, training_losses, start_time):
        """Validation, saves, and one line on the screen."""
        training_seconds = time.time() - start_time
        losses = class_losses(self._predict(self.validation_messages, self.validation_features),
                              self.validation_classes)
        texts = []
        for place, horizon in enumerate(self.horizons):
            text = "{} s {:.4f}".format(horizon, losses[place])
            if self.stop_rules[horizon].add(float(losses[place])):
                save_file({"description": self._describe(), "model": self.model.state_dict(), "step": self.step},
                          self._best_path(horizon))
                text += " best"
            texts.append(text)
        self.history.append({
            "passes": self.pass_number + self.next_step_of_pass / self.steps_of_pass, "step": self.step,
            "training_loss": float(np.mean(training_losses)), "validation_losses": [float(loss) for loss in losses],
        })
        print("  pass {:.2f}  training {:.4f}  validation {}  ({:.0f} + {:.0f} s)".format(
            self.history[-1]["passes"], self.history[-1]["training_loss"], ", ".join(texts), training_seconds,
            time.time() - start_time - training_seconds), flush=True)

    def _run_steps(self, examples, last_step):
        """Trains until a step of the pass. Returns the losses."""
        batch_size = self.config["decisions_per_step"]
        waiting_losses = []
        losses = []
        while self.next_step_of_pass < last_step:
            first = self.next_step_of_pass * batch_size
            progress = (self.pass_number + self.next_step_of_pass / self.steps_of_pass) / self.config["most_passes"]
            waiting_losses.append(self._train_step(examples[first:first + batch_size], progress))
            self.next_step_of_pass = self.next_step_of_pass + 1
            if len(waiting_losses) == STEPS_BETWEEN_PRINTS or self.next_step_of_pass == last_step:
                losses += torch.stack(waiting_losses).cpu().tolist()
                waiting_losses = []
                if not np.isfinite(losses[-1]):
                    raise RuntimeError("The loss is not a number any more. The last save is still good.")
                print("\r  step {:,} of {:,} in this pass  loss {:.3f}   ".format(
                    self.next_step_of_pass, self.steps_of_pass, np.mean(losses[-STEPS_BETWEEN_PRINTS:])),
                    end="", flush=True)
        print("\r", end="")
        return losses

    def _next_measure(self):
        """Step of the next validation, inside the pass."""
        for place in range(1, self.measures_per_pass + 1):
            step = self.steps_of_pass * place // self.measures_per_pass
            if step > self.next_step_of_pass:
                return step
        return self.steps_of_pass

    def train(self):
        """Trains until the stop rule or the last pass."""
        if self.is_finished:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self._load_training()
        self.model.train()
        while not self.is_finished:
            examples = draw_examples([len(classes) for classes in self.training_classes],
                                     self.config["seconds_between_decisions"], self.config["seed"], self.pass_number)
            self.steps_of_pass = len(examples) // self.config["decisions_per_step"]
            start_time = time.time()
            losses = self._run_steps(examples, self._next_measure())
            self._measure(losses, start_time)
            if self.next_step_of_pass == self.steps_of_pass:
                self.pass_number = self.pass_number + 1
                self.next_step_of_pass = 0
            all_stopped = all(rule.must_stop() for rule in self.stop_rules.values())
            self.is_finished = all_stopped or self.pass_number == self.config["most_passes"]
            self._save_last()

    def _predict_day(self, session_name):
        """Every decision of a day, for each horizon, with the kept weights of this horizon."""
        day = DecisionDay(self.config, self.round_config, session_name, self.root)
        result = {}
        for place, horizon in enumerate(self.horizons):
            self.model.load_state_dict(load_file(self._best_path(horizon))["model"])
            times = day.times[horizon]
            messages = DayMessages(self.settings, session_name, times, False, self.root)
            scaled = self.scalers[place].transform(day.features[horizon]).astype(np.float32)
            # Only the answer of this horizon is used, so its features fill all the places.
            features = np.repeat(scaled[:, np.newaxis], len(self.horizons), axis=1)
            result[horizon] = (times, self._predict(messages, features)[:, place])
        return result

    def write_predictions(self):
        """Probabilities of the validation and test days, for the report."""
        folder = self.root / self.config["predictions_dir"]
        paths = {horizon: folder / (self.name + "_" + str(horizon) + "s.npz") for horizon in self.horizons}
        if all(path.exists() for path in paths.values()):
            return
        start_time = time.time()
        folder.mkdir(parents=True, exist_ok=True)
        validation = self._predict_day(self.round_config["validation"])
        test = self._predict_day(self.round_config["test"])
        for horizon, path in paths.items():
            step = load_file(self._best_path(horizon))["step"]
            temporary_path = path.with_name("partial_" + path.name)
            np.savez(temporary_path, validation_times=validation[horizon][0], validation=validation[horizon][1],
                     test_times=test[horizon][0], test=test[horizon][1], step=step)
            temporary_path.replace(path)
        print("  predictions written, {:.0f} seconds".format(time.time() - start_time), flush=True)
