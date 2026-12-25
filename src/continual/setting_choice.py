"""Chooses the learning rate and the number of passes of an update."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Setting:
    """One setting of an update."""

    learning_rate: float
    passes: int


def list_settings(update_config):
    """All the settings to try, the cheapest first: fewer passes, then the lower learning rate."""
    settings = []
    for passes in sorted(update_config["passes"]):
        for learning_rate in sorted(update_config["learning_rates"]):
            settings.append(Setting(learning_rate, passes))
    return settings


def choose_setting(settings, losses, equal_bits):
    """The first setting that is almost as good as the best one. settings: the cheapest first.

    Example with equal_bits = 0.005: 5.903 (1 pass), 5.900 (2 passes), 5.899 (4 passes). 1 pass is kept.
    """
    best_loss = min(losses)
    for setting, loss in zip(settings, losses):
        if loss <= best_loss + equal_bits:
            return setting
    raise ValueError("No loss is a number")
