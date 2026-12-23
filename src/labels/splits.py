"""Purging and embargo: the training set must not know anything about the test set.

Example: the test starts at 12:00. A training label decided at 11:58 with a horizon of
5 minutes ends at 12:03, so it already contains the first 3 minutes of the test. Purging
removes it. After the test, the embargo also removes the first decisions: their features look
back at the test period. The embargo must be at least as long as the past used by the features.
"""

import numpy as np


def keep_for_training(decision_ns, end_ns, test_start_ns, test_end_ns, embargo_ns):
    """True for the decisions that can be used for training. The test is [start, end).

    end_ns: end of the horizon, not the touch of the barrier. The touch is known only later.
    """
    ends_before = np.asarray(end_ns) < test_start_ns
    starts_after = np.asarray(decision_ns) >= test_end_ns + embargo_ns
    return ends_before | starts_after
