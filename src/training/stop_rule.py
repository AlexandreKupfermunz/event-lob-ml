"""When to stop the training, and which model to keep."""


class StopRule:
    """Looks at the validation loss. Its state can be saved and read again.

    Two different questions:
    - is it the best model so far? Any gain counts.
    - is it still worth going on? Only a gain of at least `smallest_gain` counts.
    """

    def __init__(self, smallest_gain, patience):
        self.smallest_gain = smallest_gain
        self.patience = patience            # measures without a real gain before the stop
        self.best_loss = float("inf")
        self.compared_loss = float("inf")
        self.measures_without_gain = 0

    def add(self, loss):
        """Adds a measure. Returns True if it is the best one."""
        if loss <= self.compared_loss - self.smallest_gain:
            self.compared_loss = loss
            self.measures_without_gain = 0
        else:
            self.measures_without_gain = self.measures_without_gain + 1
        if loss < self.best_loss:
            self.best_loss = loss
            return True
        return False

    def must_stop(self):
        """True after too many measures without a real gain."""
        return self.measures_without_gain >= self.patience

    def read_state(self):
        """State to save."""
        return {"best_loss": self.best_loss, "compared_loss": self.compared_loss,
                "measures_without_gain": self.measures_without_gain}

    def restore(self, state):
        """Takes a saved state back."""
        self.best_loss = state["best_loss"]
        self.compared_loss = state["compared_loss"]
        self.measures_without_gain = state["measures_without_gain"]
