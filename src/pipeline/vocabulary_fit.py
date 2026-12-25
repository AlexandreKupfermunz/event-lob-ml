"""Fits the vocabulary on the training weeks. A group is kept if it is large enough in one week."""

from src.pipeline.week_choice import DRAFT_ENDING
from src.tokenizer.token_run import count_session
from src.tokenizer.vocabulary import VocabularyBuilder


def complete_config(config, chosen_paths, is_draft):
    """Adds the weeks and the markets to the config of the vocabulary."""
    completed = dict(config)
    if is_draft:
        completed["version"] = config["version"] + DRAFT_ENDING
    completed["markets"] = chosen_paths[0].token_markets()
    completed["training_weeks"] = [paths.week.name for paths in chosen_paths]
    completed["training_sessions"] = [name for paths in chosen_paths for name in paths.week.session_names]
    return completed


def count_week(builder, paths):
    """Adds the 5 sessions of one week to the counts."""
    files = {"merged_dir": paths.merged_folder(), "markets": paths.token_markets()}
    for session_name in paths.week.session_names:
        count_session(builder, files, session_name, paths.root)
        print(session_name, "counted", flush=True)
    builder.close_week()


def fit_on_weeks(config, chosen_paths):
    """Returns the vocabulary, and the builder that knows the shares of each week."""
    builder = VocabularyBuilder(config)
    for paths in chosen_paths:
        count_week(builder, paths)
    return builder.build(), builder
