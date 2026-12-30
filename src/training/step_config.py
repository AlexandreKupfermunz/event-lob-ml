"""Settings of the price steps. No PyTorch and no scikit-learn here."""

import copy

import yaml

MODEL_NAME = "steps"


def load_yaml(path):
    """Reads a YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def complete_config(config, price_config):
    """The config of phase 9 with the folders of this test, and its only model."""
    complete = copy.deepcopy(price_config)
    complete.update(config)
    direct = [model for model in price_config["finetuning"]["models"] if model["name"] == config["direct_model"]][0]
    complete["finetuning"]["models"] = [dict(copy.deepcopy(direct), name=MODEL_NAME, writer=config["writer"])]
    return complete


def load_step_configs(path, root):
    """(complete config, config of phase 9)."""
    config = load_yaml(path)
    price_config = load_yaml(root / config["price_config"])
    return complete_config(config, price_config), price_config
