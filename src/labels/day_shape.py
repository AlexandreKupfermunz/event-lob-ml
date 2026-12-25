"""The shape of the day of each market, in a small file: every label of a version uses the same one.

File: configs/labels/day_shape_<version>.json, in git. The validation and the final test only read it.
"""

import json
import pathlib

from src.labels.volatility import DayProfile


def describe_shapes(config, profiles):
    """The content of the file."""
    return {
        "version": config["version"],
        "training_weeks": config["training_weeks"],
        "volatility": config["volatility"],
        "shapes": {market: profile.shape.tolist() for market, profile in profiles.items()},
    }


def save_shapes(content, path, may_replace):
    """Writes the file. A version that exists is never replaced by another content, except a draft."""
    path = pathlib.Path(path)
    if path.exists() and not may_replace:
        if json.loads(path.read_text(encoding="utf-8")) != content:
            raise ValueError("This version already exists with another shape, change the version: " + str(path))
        return
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


def load_profiles(path):
    """market -> shape of the day."""
    content = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    bin_seconds = content["volatility"]["profile_bin_seconds"]
    return {market: DayProfile(shape, bin_seconds) for market, shape in content["shapes"].items()}
