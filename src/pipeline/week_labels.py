"""Labels of several weeks. The shape of the day is fitted on the training weeks, then used everywhere."""

import time

from src.labels.label_run import LabelResults, add_session, load_squares
from src.labels.volatility import fit_profile
from src.pipeline.week_choice import DRAFT_ENDING
from src.pipeline.week_paths import STATES


def list_sessions(all_paths):
    """The sessions of several weeks."""
    return [name for paths in all_paths for name in paths.week.session_names]


def complete_config(config, training_paths, is_draft):
    """Adds the version of the draft and the training weeks to the config of the labels."""
    completed = dict(config)
    if is_draft:
        completed["version"] = config["version"] + DRAFT_ENDING
    completed["training_weeks"] = [paths.week.name for paths in training_paths]
    completed["training_sessions"] = list_sessions(training_paths)
    return completed


def describe_market(market, paths, version):
    """The settings of a market, with its contract and its folders in one week."""
    contract = paths.week.contracts[market["name"]]
    return dict(market, symbol=contract, state_dir=paths.market_folder(contract, STATES),
                output_dir=paths.market_folder(contract, "labels_" + version))


def fit_shapes(config, training_paths):
    """Shape of the day of each market, on the training weeks only."""
    settings = config["volatility"]
    profiles = {}
    for market in config["markets"]:
        squares = []
        for paths in training_paths:
            week_market = describe_market(market, paths, config["version"])
            for session_name in paths.week.session_names:
                squares.append(load_squares(week_market, session_name, settings["step_seconds"], paths.root))
        profiles[market["name"]] = fit_profile(squares, settings["step_seconds"], settings["profile_bin_seconds"])
        print("Shape of the day of", market["name"], "fitted on", len(squares), "sessions", flush=True)
    return profiles


def label_weeks(config, profiles, training_paths, other_paths):
    """Writes the labels of every week. The labels of the report come from the training weeks only."""
    results = LabelResults(config, config["training_sessions"])
    results.profiles = profiles
    for paths in training_paths + other_paths:
        start_time = time.time()
        for market in config["markets"]:
            week_market = describe_market(market, paths, config["version"])
            for session_name in paths.week.session_names:
                add_session(results, week_market, session_name, paths.root)
        print("Week of", paths.week.name, "labelled in", round(time.time() - start_time), "seconds", flush=True)
    return results
