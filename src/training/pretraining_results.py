"""Reads the saves of the pre-training, for the report."""

from src.eda.day_windows import build_window_names
from src.evaluation.token_loss import LossTable
from src.tokenizer.vocabulary import load_vocabulary
from src.training.message_validation import PastLoss
from src.training.pretraining_run import BEST_FILE, LAST_FILE, load_file
from src.training.stream_fields import list_target_fields


def read_result(config, size_name, project_root):
    """Measures of the best model of one size. None = this size is not trained."""
    folder = project_root / config["checkpoint_dir"] / size_name
    if not (folder / LAST_FILE).exists():
        return None
    last = load_file(folder / LAST_FILE)
    best = load_file(folder / BEST_FILE)
    vocabulary = load_vocabulary(project_root / config["vocabulary_path"])
    table = LossTable(list_target_fields(config["stream"]), vocabulary.market_names,
                      build_window_names(config["windows"]))
    table.counts = best["counts"].numpy()
    table.sums = best["sums"].numpy()
    past_loss = PastLoss(config["context"])
    past_loss.counts = best["past_counts"].numpy()
    past_loss.sums = best["past_sums"].numpy()
    return {"table": table, "past_loss": past_loss, "history": last["history"], "is_finished": last["is_finished"],
            "parameter_count": best["parameter_count"], "step": best["step"]}
