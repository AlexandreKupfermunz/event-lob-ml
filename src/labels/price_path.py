"""The path of the mid price, and a fast search of the first touch of a barrier.

The search uses blocks. Example with 8 prices and a barrier at 105:

    prices      101 102 100 103 | 104 106 103 102
    max of 4        103         |      106
    max of 2     102 |  103     |   106  |  103

The left block of 4 never reaches 105, so its 4 prices are skipped in one step. The right one
does: we open it, then its left block of 2, and we find 106. A few steps replace a long walk.
"""

import numpy as np

NOT_FOUND = -1


class FirstReach:
    """Finds the first value at or above a target, from any starting row."""

    def __init__(self, values):
        self.row_count = len(values)
        self.levels = [self._fill_to_power_of_two(np.asarray(values, dtype=np.float32))]
        while len(self.levels[-1]) > 1:
            pairs = self.levels[-1].reshape(-1, 2)
            self.levels.append(np.max(pairs, axis=1))

    @staticmethod
    def _fill_to_power_of_two(values):
        """Adds values that are never reached, so that the blocks can be cut in two."""
        size = 1
        while size < len(values):
            size = size * 2
        filled = np.full(size, -np.inf, dtype=np.float32)
        filled[:len(values)] = values
        return filled

    def search(self, first_rows, targets):
        """Row of the first value >= target, from first_row included. NOT_FOUND if there is none."""
        rows = np.array(first_rows, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.float32)
        found_level = self._climb(rows, targets)
        self._descend(rows, targets, found_level)
        rows[found_level == NOT_FOUND] = NOT_FOUND
        return rows

    def maximum_between(self, first_rows, last_rows):
        """Largest value of the rows [first, last], both included.

        Only a few blocks are read: rows 1 to 6 = row 1, block 2-3, block 4-5, row 6.
        """
        left = np.array(first_rows, dtype=np.int64)
        right = np.asarray(last_rows, dtype=np.int64) + 1
        result = np.full(len(left), -np.inf, dtype=np.float32)
        for maxima in self.levels:
            is_open = left < right
            takes_left = np.flatnonzero(is_open & ((left & 1) == 1))
            result[takes_left] = np.maximum(result[takes_left], maxima[left[takes_left]])
            left[takes_left] += 1
            takes_right = np.flatnonzero(is_open & ((right & 1) == 1))
            right[takes_right] -= 1
            result[takes_right] = np.maximum(result[takes_right], maxima[right[takes_right]])
            left = left >> 1
            right = right >> 1
        return result

    def _climb(self, rows, targets):
        """Skips larger and larger blocks. Moves `rows` to the first block that reaches the target."""
        found_level = np.full(len(rows), NOT_FOUND, dtype=np.int64)
        searching = np.flatnonzero(rows < len(self.levels[0]))
        for level, maxima in enumerate(self.levels):
            blocks = rows[searching] >> level
            # A left block is tested later, inside the larger block that contains it.
            is_right_block = (blocks & 1) == 1
            is_last_level = level == len(self.levels) - 1
            is_tested = is_right_block | is_last_level
            reaches = is_tested & (maxima[blocks] >= targets[searching])
            found_level[searching[reaches]] = level
            skipped = searching[is_tested & ~reaches]
            rows[skipped] += 1 << level
            searching = searching[~reaches]
            searching = searching[rows[searching] < len(self.levels[0])]
        return found_level

    def _descend(self, rows, targets, found_level):
        """Opens the blocks, from large to small, until one single row is left."""
        for level in range(len(self.levels) - 1, 0, -1):
            opened = np.flatnonzero(found_level >= level)
            left_blocks = rows[opened] >> (level - 1)
            is_left_enough = self.levels[level - 1][left_blocks] >= targets[opened]
            rows[opened[~is_left_enough]] += 1 << (level - 1)


class PricePath:
    """Mid price of one session: one row each time it changes. Only valid quotes are used."""

    def __init__(self, quotes):
        times = quotes.ts_ns[quotes.is_valid]
        mids = quotes.mid[quotes.is_valid]
        spreads = quotes.spread[quotes.is_valid]
        is_change = np.ones(len(mids), dtype=bool)
        is_change[1:] = mids[1:] != mids[:-1]
        self.ts_ns = times[is_change]
        self.mid = mids[is_change]
        self.spread = spreads[is_change]
        self._upward = FirstReach(self.mid)
        self._downward = FirstReach(-self.mid)

    def mid_at(self, times_ns):
        """Last known mid price at each time. NaN before the first quote."""
        rows = np.searchsorted(self.ts_ns, times_ns, side="right") - 1
        return np.where(rows >= 0, self.mid[rows], np.nan)

    def high_low_between(self, start_ns, end_ns):
        """Highest and lowest mid price from start to end. The price already there at the start counts.

        NaN when there is no quote yet at the start.
        """
        first_rows = np.searchsorted(self.ts_ns, start_ns, side="right") - 1
        last_rows = np.searchsorted(self.ts_ns, end_ns, side="right") - 1
        is_known = first_rows >= 0
        first_rows = np.maximum(first_rows, 0)
        highs = self._upward.maximum_between(first_rows, last_rows)
        lows = -self._downward.maximum_between(first_rows, last_rows)
        return np.where(is_known, highs, np.nan), np.where(is_known, lows, np.nan)

    def first_touch(self, times_ns, start_mids, barriers):
        """Row of the first touch of each barrier, strictly after each time.

        Returns (up_rows, down_rows). NOT_FOUND = never touched until the end of the session.
        """
        first_rows = np.searchsorted(self.ts_ns, times_ns, side="right")
        return self.first_touch_from(first_rows, start_mids, barriers)

    def first_touch_from(self, first_rows, middles, distances):
        """The same, from given rows. The first row counts."""
        up_rows = self._upward.search(first_rows, middles + distances)
        down_rows = self._downward.search(first_rows, distances - middles)
        return up_rows, down_rows
