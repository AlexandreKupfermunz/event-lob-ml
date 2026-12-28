"""Fine-tuning of the transformer on the barriers with several weeks (phase 9), with or without summaries.

Same training as `finetuning_run.py`. What changes: many training days, a complete week for the controls, two
test weeks, and the older past in summaries when the model has the setting `past`.
"""

import time

import numpy as np
import torch

from src.models.decision_transformer import SummaryDecisionTransformer
from src.models.past_summaries import PastSummarizer
from src.tokenizer.mirror import mirror_tokens
from src.training import finetuning_run
from src.training.decision_day import DecisionDay, scale_features
from src.training.finetuning_run import DayMessages, FineTuning
from src.training.past_blocks import build_layout, describe_blocks, read_past
from src.training.price_days import (CHOICE, TEST, TRAINING, is_compared, list_sessions, prediction_path,
                                     write_predictions)
from src.training.pretraining_run import load_file


class DayMessagesWithPast(DayMessages):
    """The last messages one by one, and the older ones in blocks. `read` returns 3 arrays."""

    def __init__(self, settings, session_name, decision_times, with_mirror, root, layout):
        super().__init__(settings, session_name, decision_times, with_mirror, root)
        self.layout = layout

    def read(self, decisions, is_mirrored):
        """(last messages, messages of the blocks, numbers of the blocks)."""
        recent = super().read(decisions, is_mirrored)
        tokens = np.empty((len(decisions), self.layout.message_count, len(self.columns)), dtype=np.uint8)
        numbers = []
        for place, decision in enumerate(decisions):
            last_message = int(self.last_messages[decision])
            past, times = read_past(self.session, last_message, self.context_length, self.layout)
            if is_mirrored == 1:
                past = mirror_tokens(past, self.session.vocabulary)
            tokens[place] = past[:, self.columns]
            last_time = int(self.session.times[self.session.rows.read(last_message, 1)[0]])
            numbers.append(describe_blocks(times, last_time, self.layout))
        return recent, tokens, np.stack(numbers)


class SeveralDays:
    """Reads the messages of several days as if they were one day."""

    def __init__(self, days, counts):
        """counts: number of decisions of each day."""
        self.days = days
        self.ends = np.cumsum(counts)

    def read(self, decisions, is_mirrored):
        """decisions: numbers that go on from one day to the next one, in order."""
        day_numbers = np.searchsorted(self.ends, decisions, side="right")
        parts = []
        for number in np.unique(day_numbers):
            first = 0
            if number > 0:
                first = self.ends[number - 1]
            parts.append(self.days[number].read(decisions[day_numbers == number] - first, is_mirrored))
        if isinstance(parts[0], tuple):
            return tuple(np.concatenate(arrays) for arrays in zip(*parts))
        return np.concatenate(parts)


def build_run_config(config):
    """The settings, as `FineTuning` wants them."""
    settings = {name: value for name, value in config["finetuning"].items() if name != "models"}
    for name in ["vocabulary_path", "tokens_dir", "features_dir", "checkpoint_dir", "predictions_dir", "horizons",
                 "barrier_multiple"]:
        settings[name] = config[name]
    round_config = {"name": "weeks", "labels_dir": config["labels_dir"], "checkpoint": settings.pop("checkpoint"),
                    "training": list_sessions(config, TRAINING), "validation": list_sessions(config, CHOICE),
                    "test": list_sessions(config, TEST)}
    return settings, round_config


class PriceFineTuning(FineTuning):
    """One model of phase 9 on several weeks."""

    def __init__(self, config, model_config, root, device):
        self.price_config = config
        self.layout = None
        if "past" in model_config:
            self.layout = build_layout(model_config["past"])
        settings, round_config = build_run_config(config)
        super().__init__(settings, model_config, round_config, root, device)

    def _build_name(self):
        """There is one single round."""
        return self.model_config["name"]

    def _build_model(self, saved_weights):
        """Adds the network of the summaries, if the model has some."""
        model = super()._build_model(saved_weights)
        if self.layout is None:
            return model
        past = self.model_config["past"]
        reader = model.reader
        torch.manual_seed(self.config["seed"])
        summarizer = PastSummarizer([table.num_embeddings for table in reader.input_tables], self.layout,
                                    past["message_width"], past["block_width"], reader.settings.width)
        feature_count = model.answers[0].in_features - reader.settings.width
        return SummaryDecisionTransformer(reader, self.horizons, feature_count, summarizer)

    def _open_messages(self, session_name, times, with_mirror):
        """Messages of the decisions of a day."""
        if self.layout is None:
            return finetuning_run.DayMessages(self.settings, session_name, times, with_mirror, self.root)
        return DayMessagesWithPast(self.settings, session_name, times, with_mirror, self.root, self.layout)

    def _load_training(self):
        """Every training day, then the decisions of the controls."""
        self.training_messages = []
        self.training_classes = []
        self.training_features = []
        for day in self.days:
            times = day.common_times()
            classes, features = day.take(times)
            self.training_messages.append(self._open_messages(day.session_name, times, True))
            self.training_classes.append(classes)
            self.training_features.append(scale_features(self.scalers, features))
        self._load_validation()

    def _load_validation(self):
        """Decisions of the whole sessions of the choice week, one every N seconds."""
        messages = []
        classes = []
        features = []
        for session_name in self.round_config["validation"]:
            day = DecisionDay(self.config, self.round_config, session_name, self.root)
            times = day.common_times()[::self.config["seconds_between_choice_decisions"]]
            day_classes, day_features = day.take(times)
            messages.append(self._open_messages(session_name, times, False))
            classes.append(day_classes)
            features.append(scale_features(self.scalers, day_features))
        self.validation_messages = SeveralDays(messages, [len(part) for part in classes])
        self.validation_classes = np.concatenate(classes)
        self.validation_features = np.concatenate(features)

    def _collect_messages(self, examples):
        """One array, or 3 arrays with the summaries."""
        if self.layout is None:
            return super()._collect_messages(examples)
        parts = [self.training_messages[day].read(np.array([decision]), is_mirrored)
                 for day, is_mirrored, decision in examples]
        return tuple(np.concatenate(arrays) for arrays in zip(*parts))

    def _score(self, messages, features):
        """Scores of the model, from arrays."""
        if self.layout is None:
            return super()._score(messages, features)
        recent, past_tokens, past_numbers = messages
        # The past is sent as bytes, then changed on the GPU: 4 times less to send.
        return self.model(torch.from_numpy(recent.astype(np.int32)).to(self.device),
                          torch.from_numpy(features).to(self.device),
                          torch.from_numpy(past_tokens).to(self.device).int(),
                          torch.from_numpy(past_numbers).to(self.device))

    def _predict_compared(self, session_names, place, horizon):
        """Probabilities of the compared decisions of some days, at one horizon. Returns (times, probabilities)."""
        all_times = []
        parts = []
        for session_name in session_names:
            day = DecisionDay(self.config, self.round_config, session_name, self.root)
            is_chosen = is_compared(self.price_config, session_name, day.times[horizon])
            times = day.times[horizon][is_chosen]
            scaled = self.scalers[place].transform(day.features[horizon][is_chosen]).astype(np.float32)
            # Only the answer of this horizon is used, so its features fill all the places.
            features = np.repeat(scaled[:, np.newaxis], len(self.horizons), axis=1)
            parts.append(self._predict(self._open_messages(session_name, times, False), features)[:, place])
            all_times.append(times)
        return np.concatenate(all_times), np.concatenate(parts)

    def write_predictions(self):
        """The test weeks are opened only here, by the kept weights."""
        for place, horizon in enumerate(self.horizons):
            path = prediction_path(self.price_config, self.name, horizon, self.root)
            if path.exists():
                continue
            start_time = time.time()
            best = load_file(self._best_path(horizon))
            self.model.load_state_dict(best["model"])
            choice = self._predict_compared(self.round_config["validation"], place, horizon)
            test = self._predict_compared(self.round_config["test"], place, horizon)
            write_predictions(path, choice, test, "step {:,}".format(best["step"]))
            print("  predictions at {} s written, {:.0f} seconds".format(horizon, time.time() - start_time), flush=True)
