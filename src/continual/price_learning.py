"""The fine-tuned transformer goes on learning during a week: next messages and prices that are already known.

Two kinds of steps, mixed inside a slot, each one with its own optimizer:
- message step: as in the pre-training, on the messages of the slot;
- price step: as in the fine-tuning, on the decisions whose answers are known at the end of the slot.
"""

import numpy as np
import torch
import torch.nn.functional as functional

from src.continual.price_plan import list_known_decisions
from src.continual.same_day_plan import slot_bounds
from src.continual.slot_blocks import count_whole_blocks, draw_slot_blocks, find_slot_places, seed_of_day
from src.tokenizer.vocabulary import load_vocabulary
from src.training.blocks import draw_training_blocks
from src.training.decision_day import DecisionDay, scale_features
from src.training.device import use_precision
from src.training.message_validation import NATS_TO_BITS
from src.training.optimizer import build_optimizer, find_learning_rate
from src.training.price_days import is_compared
from src.training.price_finetuning import PriceFineTuning
from src.training.pretraining_run import MessageSession, build_model, learn_from_blocks, load_file, save_file

HEAD_PARTS = ["heads", "known_tables"]
STEPS_BETWEEN_READS = 100
DAYS_IN_MEMORY = 2
MESSAGE_STEP, PRICE_STEP = 0, 1


class PriceDay:
    """Decisions, answers and messages of one session."""

    def __init__(self, tuning, session_name):
        day = DecisionDay(tuning.config, tuning.round_config, session_name, tuning.root)
        self.name = session_name
        self.times = day.common_times()
        self.classes, features = day.take(self.times)
        self.features = scale_features(tuning.scalers, features)
        self.messages = tuning._open_messages(session_name, self.times, True)
        self.session = self.messages.session
        self.is_compared = is_compared(tuning.price_config, session_name, self.times)


class PriceLearner:
    """The model, its two optimizers, and the days. One learner does several runs, one after the other."""

    def __init__(self, config, price_config, root, device):
        self.config = config
        self.root = root
        self.device = device
        model_config = [model for model in price_config["finetuning"]["models"] if model["name"] == config["model"]][0]
        self.tuning = PriceFineTuning(price_config, model_config, root, device)
        self.model = self.tuning.model
        self.horizons = price_config["horizons"]
        self.finetuned_path = self.tuning._best_path(config["start_horizon"])
        # Built before the heads are added: the price never changes them.
        self.price_groups = self.tuning.optimizer.param_groups
        self.answer_rate = price_config["finetuning"]["answer_learning_rate"]
        self._add_heads()
        self.message_settings = {"stream": price_config["stream"], "context": self.tuning.settings["context"],
                                 "precision": price_config["finetuning"]["precision"],
                                 "largest_gradient": config["largest_gradient"]}
        self.days = {}

    def _add_heads(self):
        """The heads of the next message, from the pre-training. The fine-tuning had removed them."""
        saved = load_file(self.root / self.config["heads_checkpoint"])
        vocabulary = load_vocabulary(self.root / self.tuning.config["vocabulary_path"])
        pretrained = build_model({**self.tuning.settings, "seed": 0}, self.tuning.settings["size"], vocabulary)
        pretrained.load_state_dict(saved["model"])
        for part in HEAD_PARTS:
            setattr(self.model.reader, part, getattr(pretrained, part).to(self.device))

    def open_day(self, name):
        """Opens a day when it is needed. Only the two last used days stay in memory."""
        day = self.days.pop(name, None)
        if day is None:
            if len(self.days) == DAYS_IN_MEMORY:
                del self.days[next(iter(self.days))]
            day = PriceDay(self.tuning, name)
        self.days[name] = day                    # the last used day is always the last one of the dictionary
        return day

    def prepare_heads(self, path, session_names):
        """The heads learn to read the fine-tuned transformer. The transformer itself does not change."""
        weights = load_file(self.finetuned_path)["model"]
        missing, unknown = self.model.load_state_dict(weights, strict=False)
        if len(unknown) > 0 or any(not name.startswith("reader.heads.") and not name.startswith("reader.known_tables.")
                                   for name in missing):
            raise ValueError("The fine-tuned model has other parts")
        settings = self.config["heads"]
        head_modules = torch.nn.ModuleList([getattr(self.model.reader, part) for part in HEAD_PARTS])
        self.model.requires_grad_(False)
        head_modules.requires_grad_(True)
        optimizer = build_optimizer(head_modules, settings["learning_rate"], self.config["weight_decay"])
        sessions = [MessageSession(self.tuning.settings, name, self.root) for name in session_names]
        blocks = draw_training_blocks([len(session.rows) for session in sessions], self.message_settings["context"],
                                      self.config["seed"], 0)
        batch_size = self.config["sequences_per_step"]
        step_count = min(settings["steps"], len(blocks) // batch_size)
        losses = []
        for step in range(step_count):
            rate = find_learning_rate(settings, step, step / step_count)
            losses.append(learn_from_blocks(self.model.reader, optimizer, sessions,
                                            blocks[step * batch_size:(step + 1) * batch_size], self.message_settings,
                                            rate, self.device))
        self.model.requires_grad_(True)
        bits = torch.stack(losses).cpu().double().numpy() * NATS_TO_BITS
        for name, before in weights.items():
            if not torch.equal(before, self.model.state_dict()[name].cpu()):
                raise RuntimeError("The transformer changed while the heads were learning: " + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"model": self.model.state_dict(), "bits": bits.tolist()}, path)
        return float(bits[:50].mean()), float(bits[-50:].mean())

    def start(self, path):
        """Goes back to the weights of the start, with new optimizers."""
        self.model.load_state_dict(load_file(path)["model"])
        self.message_optimizer = build_optimizer(self.model.reader, 1.0, self.config["weight_decay"])
        groups = []
        for group in self.price_groups:
            rate = self.config["transformer_learning_rate"]
            if group["highest_rate"] == self.answer_rate:
                rate = self.config["answer_learning_rate"]
            groups.append({"params": group["params"], "weight_decay": self.config["weight_decay"] *
                           float(group["weight_decay"] > 0), "highest_rate": rate})
        self.price_optimizer = torch.optim.AdamW(groups, lr=self.config["transformer_learning_rate"])
        self.message_step = 0
        self.price_step = 0

    def _warm_up_share(self, step):
        """From 0 to 1 during the first steps, then always 1."""
        return min(1.0, (step + 1) / self.config["warm_up_steps"])

    def _learn_messages(self, session, starts, message_rate):
        """One message step."""
        rate = message_rate * self._warm_up_share(self.message_step)
        self.message_step = self.message_step + 1
        return learn_from_blocks(self.model.reader, self.message_optimizer, [session],
                                 [(0, start) for start in starts], self.message_settings, rate, self.device)

    def _learn_prices(self, day, examples):
        """One price step. examples: [example, (decision, is mirrored)]."""
        parts = [day.messages.read(examples[place:place + 1, 0], examples[place, 1]) for place in range(len(examples))]
        messages = tuple(np.concatenate(arrays) for arrays in zip(*parts))
        classes = day.classes[examples[:, 0]]
        classes = np.where(examples[:, 1:2] == 1, 2 - classes, classes)
        with use_precision(self.device, self.message_settings["precision"]):
            scores = self.tuning._score(messages, day.features[examples[:, 0]])
        loss = functional.cross_entropy(scores.flatten(0, 1), torch.from_numpy(classes).to(self.device).flatten())
        share = self._warm_up_share(self.price_step)
        self.price_step = self.price_step + 1
        weights = []
        for group in self.price_optimizer.param_groups:
            group["lr"] = group["highest_rate"] * share
            weights += group["params"]
        self.price_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, self.config["largest_gradient"])
        self.price_optimizer.step()
        return loss.detach()

    def _draw_message_batches(self, day, slot, numbers):
        """Blocks of the messages of the slot."""
        first_place, end_place = find_slot_places(day.session, day.name, slot, self.config["slot_minutes"])
        context = self.message_settings["context"]
        block_count = count_whole_blocks(end_place - first_place, context)
        starts = draw_slot_blocks(first_place, end_place, context, block_count, numbers)
        size = self.config["sequences_per_step"]
        return [starts[first:first + size] for first in range(0, block_count - size + 1, size)]

    def _draw_price_batches(self, day, slot, generator):
        """Decisions of the slot with a known answer, normal and mirrored."""
        start_ns, end_ns = slot_bounds(day.name, slot, self.config["slot_minutes"])
        decisions = list_known_decisions(day.times, start_ns, end_ns, max(self.horizons),
                                         self.config["seconds_between_learned_decisions"])
        examples = np.concatenate([np.stack([decisions, np.full(len(decisions), is_mirrored)], axis=1)
                                   for is_mirrored in [0, 1]])
        generator.shuffle(examples)
        size = self.config["decisions_per_step"]
        return [examples[first:first + size] for first in range(0, len(examples) - size + 1, size)]

    def learn_slot(self, day_name, slot, message_rate):
        """Learns one slot that is over. The blocks and their order depend only on the seed, the day and the slot."""
        day = self.open_day(day_name)
        numbers = [self.config["seed"], seed_of_day(day_name), slot]
        generator = np.random.default_rng(numbers + [1])
        price_batches = self._draw_price_batches(day, slot, generator)
        message_batches = []
        if message_rate > 0:
            message_batches = self._draw_message_batches(day, slot, numbers + [0])
        kinds = np.array([MESSAGE_STEP] * len(message_batches) + [PRICE_STEP] * len(price_batches), dtype=np.int64)
        generator.shuffle(kinds)
        places = {MESSAGE_STEP: 0, PRICE_STEP: 0}
        waiting_losses = []
        self.model.train()
        for kind in kinds.tolist():
            if kind == MESSAGE_STEP:
                loss = self._learn_messages(day.session, message_batches[places[kind]], message_rate)
            else:
                loss = self._learn_prices(day, price_batches[places[kind]])
            places[kind] += 1
            waiting_losses.append(loss)
            if len(waiting_losses) == STEPS_BETWEEN_READS:
                self._read_losses(waiting_losses)
                waiting_losses = []
        self._read_losses(waiting_losses)

    @staticmethod
    def _read_losses(waiting_losses):
        """Stops if a loss is not a number."""
        if len(waiting_losses) > 0 and not torch.isfinite(torch.stack(waiting_losses)).all().item():
            raise RuntimeError("The loss is not a number any more. The last save is still good.")

    def predict_slot(self, day_name, slot):
        """Compared decisions of a slot. Returns (times, classes, probabilities [decision, horizon, class])."""
        day = self.open_day(day_name)
        start_ns, end_ns = slot_bounds(day_name, slot, self.config["slot_minutes"])
        decisions = np.flatnonzero(day.is_compared & (day.times >= start_ns) & (day.times < end_ns))
        size = self.config["decisions_per_step"]
        parts = []
        self.model.eval()
        for first in range(0, len(decisions), size):
            chosen = decisions[first:first + size]
            with torch.no_grad(), use_precision(self.device, self.message_settings["precision"]):
                scores = self.tuning._score(day.messages.read(chosen, 0), day.features[chosen])
            parts.append(torch.softmax(scores, dim=2).cpu().numpy())
        return day.times[decisions], day.classes[decisions], np.concatenate(parts).astype(np.float64)

    def read_state(self):
        """Everything that changes while learning."""
        return {"model": self.model.state_dict(), "message_optimizer": self.message_optimizer.state_dict(),
                "price_optimizer": self.price_optimizer.state_dict(), "message_step": self.message_step,
                "price_step": self.price_step}

    def restore_state(self, state):
        """Takes a saved state back."""
        self.model.load_state_dict(state["model"])
        self.message_optimizer.load_state_dict(state["message_optimizer"])
        self.price_optimizer.load_state_dict(state["price_optimizer"])
        self.message_step = state["message_step"]
        self.price_step = state["price_step"]
