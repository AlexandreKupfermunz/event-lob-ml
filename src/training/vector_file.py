"""Files of the state vectors of the transformer (phase 9). No PyTorch here: the regression reads them.

<model>/<date>.normal.vectors.npy   float32, one row per decision, one column per number of the state
<model>/<date>.normal.times.npy     int64, decision_ts_ns of each row
<model>/<date>.normal.json          which model, which tokens
"mirror" instead of "normal": the same messages with up and down exchanged.
"""

import json
import pathlib

import numpy as np

from src.tokenizer.token_file import write_array

NORMAL = "normal"
MIRROR = "mirror"


def build_vector_paths(folder, model_name, session_name, kind):
    """Paths of the three files. kind: NORMAL or MIRROR."""
    start = str(pathlib.Path(folder) / model_name / (session_name + "." + kind))
    return {
        "vectors": pathlib.Path(start + ".vectors.npy"),
        "times": pathlib.Path(start + ".times.npy"),
        "metadata": pathlib.Path(start + ".json"),
    }


def is_complete(paths, description):
    """True if these vectors are already written. Refuses vectors made with other settings."""
    if not paths["metadata"].exists():
        return False
    if json.loads(paths["metadata"].read_text(encoding="utf-8")) != description:
        raise ValueError("These vectors were made with other settings: " + str(paths["metadata"]))
    return True


def write_vectors(paths, vectors, times_ns, description):
    """The metadata file comes last: without it, the vectors are not complete."""
    paths["vectors"].parent.mkdir(parents=True, exist_ok=True)
    write_array(paths["vectors"], vectors)
    write_array(paths["times"], times_ns)
    paths["metadata"].write_text(json.dumps(description, indent=1) + "\n", encoding="utf-8")


def read_vectors(folder, model_name, session_name, kind, times_ns):
    """Vectors of these decisions, in the same order. A missing decision is an error."""
    paths = build_vector_paths(folder, model_name, session_name, kind)
    if not paths["metadata"].exists():
        raise ValueError("Vectors not complete, run extract_vectors.py: " + str(paths["metadata"]))
    all_times = np.load(paths["times"])
    rows = np.minimum(np.searchsorted(all_times, times_ns), len(all_times) - 1)
    if not np.array_equal(all_times[rows], times_ns):
        raise ValueError("A decision has no vector in " + str(paths["vectors"]))
    return np.load(paths["vectors"], mmap_mode="r")[rows]
