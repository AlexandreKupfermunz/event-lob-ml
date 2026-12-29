"""The whole same-day test on the price, in a fixed order. What is already done is not done again.

1. The heads of the next message learn to read the fine-tuned transformer (old messages only).
2. Settings week: the frozen model, then one training for each message rate.
3. Choice of the rate, with the rule of the journal.
4. Test weeks, with this rate. Their days are opened only now.
"""

import time

import numpy as np
import torch

from src.continual.price_learning import PriceLearner
from src.continual.price_plan import (CONTINUOUS, FROZEN, choose_message_rate, list_days, mean_loss,
                                      plan_frozen_week, plan_learning_week, predictions_path, read_version)
from src.continual.same_day_plan import Learn, slot_bounds
from src.continual.update_run import fingerprint
from src.training.price_days import CHOICE, prediction_path, read_predictions
from src.training.pretraining_run import LAST_FILE, load_file, save_file

START_FILE = "start.pt"
RUN_SETTINGS = ["model", "heads", "slot_minutes", "seconds_between_learned_decisions", "decisions_per_step",
                "transformer_learning_rate", "answer_learning_rate", "sequences_per_step", "warm_up_steps",
                "weight_decay", "largest_gradient", "seed"]
LARGEST_DIFFERENCE = 0.02              # with the probabilities saved in phase 9: only the noise of bfloat16


class PriceExperiment:
    """Runs all the plans of the config."""

    def __init__(self, config, price_config, root, device):
        self.config = config
        self.price_config = price_config
        self.root = root
        self.learner = PriceLearner(config, price_config, root, device)
        self.folder = root / config["checkpoint_dir"]
        self.start_path = self.folder / START_FILE
        self.window = price_config["window"]

    def prepare(self):
        """Makes the start weights, once."""
        if not self.start_path.exists():
            start_time = time.time()
            first, last = self.learner.prepare_heads(self.start_path, list_days(self.config["heads"]["week"]))
            print("  heads of the next message: {:.3f} then {:.3f} bits, {:.0f} seconds".format(
                first, last, time.time() - start_time), flush=True)
        self.start_sha256 = fingerprint(self.start_path)

    def _describe(self, plan):
        """Everything that defines a run. A save of another run is refused."""
        description = {name: self.config[name] for name in RUN_SETTINGS}
        description.update({"name": plan.name, "message_rate": plan.message_rate, "actions": len(plan.actions),
                            "start_sha256": self.start_sha256})
        return description

    def _restore(self, plan, last_path):
        """Returns (next action, parts, seconds of learning) of the last save."""
        if not last_path.exists():
            return 0, [], 0.0
        saved = load_file(last_path)
        if saved["description"] != self._describe(plan):
            raise ValueError("This folder has a run with other settings: " + str(last_path.parent))
        self.learner.restore_state(saved["state"])
        print("  {}: going on from action {}".format(plan.name, saved["next_action"]), flush=True)
        parts = [(version, *[array.numpy() for array in arrays]) for version, arrays in saved["parts"]]
        return saved["next_action"], parts, saved["seconds"]

    def _save(self, plan, last_path, next_action, parts, seconds):
        """Saves everything needed to go on."""
        last_path.parent.mkdir(parents=True, exist_ok=True)
        tensors = [(part[0], [torch.from_numpy(array) for array in part[1:]]) for part in parts]
        save_file({"description": self._describe(plan), "state": self.learner.read_state(),
                   "next_action": next_action, "parts": tensors, "seconds": seconds}, last_path)

    def _measure(self, action, learned_until):
        """Predictions of one slot. Nothing after its start can be learned already."""
        if slot_bounds(action.day, action.slot, self.config["slot_minutes"])[0] < learned_until.get(action.day, 0):
            raise RuntimeError("A slot to measure was already learned: " + str(action))
        return (action.version, *self.learner.predict_slot(action.day, action.slot))

    def run_plan(self, plan):
        """Does all the actions of a run, and writes its predictions."""
        path = predictions_path(self.config, plan.name, self.root)
        if path.exists():
            print("  {}: already done".format(plan.name), flush=True)
            return
        last_path = self.folder / plan.name / LAST_FILE
        self.learner.start(self.start_path)
        next_action, parts, seconds = self._restore(plan, last_path)
        learned_until = {}
        last_save = time.time()
        for number, action in enumerate(plan.actions):
            is_learning = isinstance(action, Learn)
            if number >= next_action:
                if is_learning:
                    start_time = time.time()
                    self.learner.learn_slot(action.day, action.slot, plan.message_rate)
                    seconds += time.time() - start_time
                else:
                    parts.append(self._measure(action, learned_until))
                print("\r  {}  {} of {}   ".format(plan.name, number + 1, len(plan.actions)), end="", flush=True)
                if time.time() - last_save >= self.config["seconds_between_saves"]:
                    self._save(plan, last_path, number + 1, parts, seconds)
                    last_save = time.time()
            if is_learning:
                learned_until[action.day] = slot_bounds(action.day, action.slot, self.config["slot_minutes"])[1]
        self._write(path, parts, seconds)
        last_path.unlink(missing_ok=True)
        self._print_losses(plan, seconds)

    def _write(self, path, parts, seconds):
        """The final file. The name is temporary until the file is complete."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name("partial_" + path.name)
        np.savez(temporary_path, versions=np.concatenate([np.full(len(part[1]), part[0]) for part in parts]),
                 times=np.concatenate([part[1] for part in parts]),
                 classes=np.concatenate([part[2] for part in parts]),
                 probabilities=np.concatenate([part[3] for part in parts]), seconds=seconds)
        temporary_path.replace(path)

    def _print_losses(self, plan, seconds):
        """One line on the screen."""
        version = FROZEN
        if plan.message_rate is not None:
            version = CONTINUOUS
        saved = read_version(self.config, plan.name, version, self.root)
        texts = ["{} s {:.4f}".format(horizon, mean_loss(saved["probabilities"][:, place], saved["classes"][:, place]))
                 for place, horizon in enumerate(self.price_config["horizons"])]
        print("\r  {}: {} loss {}, {:.0f} min of learning{}".format(plan.name, version, ", ".join(texts), seconds / 60,
                                                                  " " * 20), flush=True)

    def check_frozen(self):
        """On the settings week, the start must give the predictions of phase 9 again."""
        name = plan_frozen_week(self.config, self.window, self.config["settings_week"]).name
        found = read_version(self.config, name, FROZEN, self.root)
        horizon = self.config["start_horizon"]
        expected = read_predictions(prediction_path(self.price_config, self.config["model"], horizon, self.root))
        times, places, expected_places = np.intersect1d(found["times"], expected[CHOICE + "_times"],
                                                        return_indices=True)
        place = self.price_config["horizons"].index(horizon)
        difference = np.abs(found["probabilities"][places, place] - expected[CHOICE][expected_places]).max()
        print("  largest difference with phase 9: {:.4f}, {:,} decisions".format(difference, len(times)), flush=True)
        if len(times) == 0 or difference > LARGEST_DIFFERENCE:
            raise RuntimeError("The start model is not the one of phase 9")

    def run(self):
        """The whole test."""
        self.prepare()
        week = self.config["settings_week"]
        print("Settings week: " + week, flush=True)
        self.run_plan(plan_frozen_week(self.config, self.window, week))
        self.check_frozen()
        for rate in self.config["message_learning_rates"]:
            self.run_plan(plan_learning_week(self.config, self.window, rate, week))
        rate, _ = choose_message_rate(self.config, self.window, self.root)
        print("  Kept: message rate {}".format(rate), flush=True)
        for week in self.config["test_weeks"]:
            print("Test week: " + week, flush=True)
            self.run_plan(plan_frozen_week(self.config, self.window, week))
            self.run_plan(plan_learning_week(self.config, self.window, rate, week))
