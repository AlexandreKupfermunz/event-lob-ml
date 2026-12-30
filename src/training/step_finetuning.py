"""Fine-tuning of the transformer with summaries, with price steps in the place of the direct answer.

Everything is the training of phase 9 (`price_finetuning.py`): same start, same decisions in the same order, same
passes, same controls. Two things change: the loss is the one of the words, and a probability is a count of futures.
"""

import numpy as np
import torch

from src.labels.step_file import read_session_steps
from src.models.future_drawing import CLASS_COUNT, counts_to_probabilities, draw_classes
from src.models.step_transformer import StepTransformer
from src.tokenizer.step_words import read_words
from src.training.device import use_precision
from src.training.price_finetuning import PriceFineTuning
from src.training.step_words_data import DecisionWords, build_word_batch


class StepFineTuning(PriceFineTuning):
    """config: the result of `complete_config` (step_config.py)."""

    def __init__(self, config, model_config, root, device):
        super().__init__(config, model_config, root, device)
        self.words = read_words(root / config["words_path"], self.horizons)
        self.future_count = model_config["writer"]["futures_per_control"]
        self.drawn_places = list(range(len(self.horizons)))

    def _build_model(self, saved_weights):
        """The direct model is built first, so the summaries start with the same weights."""
        direct_model = super()._build_model(saved_weights)
        torch.manual_seed(self.config["seed"])
        return StepTransformer(direct_model, self.model_config["writer"]["width"])

    def _load_training(self):
        """The words of every training day too."""
        super()._load_training()
        self.training_words = []
        for day in self.days:
            times = day.common_times()
            self.training_words.append([
                DecisionWords(read_session_steps(self.price_config, day.session_name, horizon, self.root),
                              self.words[horizon], times) for horizon in self.horizons])

    def _compute_contexts(self, messages, features):
        """What the writers know: [decision, horizon, context]."""
        with use_precision(self.device, self.config["precision"]):
            return self._score(messages, features)

    def _compute_loss(self, examples):
        """Mean over the horizons of the loss per word, in nats."""
        features = np.stack([self.training_features[day][decision] for day, _, decision in examples])
        contexts = self._compute_contexts(self._collect_messages(examples), features)
        losses = []
        for place, writer in enumerate(self.model.writers):
            words = build_word_batch([self.training_words[day][place].read(decision, is_mirrored)
                                      for day, is_mirrored, decision in examples], self.device)
            losses.append(writer.word_losses(contexts[:, place], words).sum() / words.is_word.sum())
        return torch.stack(losses).mean()

    def _predict(self, messages, features):
        """Shares of the drawn futures: [decision, horizon, class]. The same draws at each call.

        A horizon that is not in `drawn_places` stays empty (NaN).
        """
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.model_config["writer"]["draw_seed"])
        batch_size = self.config["decisions_per_step"]
        time_values = [torch.from_numpy(self.words[horizon].time_values).to(self.device)
                       for horizon in self.horizons]
        parts = []
        self.model.eval()
        for first in range(0, len(features), batch_size):
            decisions = np.arange(first, min(first + batch_size, len(features)))
            inputs = messages.read(decisions, 0)
            with torch.no_grad():
                contexts = self._compute_contexts(inputs, features[decisions])
                shares = torch.full((len(decisions), len(self.horizons), CLASS_COUNT), float("nan"))
                for place in self.drawn_places:
                    counts = draw_classes(self.model.writers[place], contexts[:, place], time_values[place],
                                          self.future_count, generator)
                    shares[:, place] = counts_to_probabilities(counts).cpu()
            parts.append(shares.numpy())
        self.model.train()
        return np.concatenate(parts).astype(np.float64)

    def _predict_compared(self, session_names, place, horizon):
        """Draws the futures of this horizon only: the other one is not used."""
        self.drawn_places = [place]
        return super()._predict_compared(session_names, place, horizon)

    def write_predictions(self):
        """More futures than in the controls."""
        self.future_count = self.model_config["writer"]["futures"]
        super().write_predictions()
