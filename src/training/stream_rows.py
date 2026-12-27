"""Where are the messages of the stream in the token file? With a mark from time to time, not a complete list.

NQ alone is read inside the merged NQ + ES files. The complete list of its rows takes 8 bytes per message:
6 GB for the 9 training weeks. Here, only the row of one message out of 1,024 is kept.
Example: to read messages 5,000 to 5,010, we go to the mark of message 4,096 (4 x 1,024), we look for the NQ
rows between this mark and the next one, and we skip the 904 first ones.
"""

import numpy as np

from src.tokenizer.fields import FIELD_COLUMNS
from src.tokenizer.token_file import is_market_row
from src.training.stream_fields import MERGED

MARK_SPACING = 1024
CHUNK_ROWS = 4_000_000


class StreamRows:
    """The rows of one session. A place = number of a message in the stream, from 0."""

    def __init__(self, tokens, vocabulary, stream_name):
        self.tokens = tokens
        self.vocabulary = vocabulary
        self.stream_name = stream_name
        self.message_count = 0
        self.marks = np.empty(0, dtype=np.int64)
        self._build_marks()

    def __len__(self):
        """Number of messages of the stream, [SESSION_START] included."""
        return self.message_count

    def _find_rows(self, first_row, end_row):
        """Rows of the stream in one part of the file, end_row excluded."""
        if self.stream_name == MERGED:
            return np.arange(first_row, end_row)
        market_ids = np.asarray(self.tokens[first_row:end_row, FIELD_COLUMNS["market"]])
        return first_row + np.flatnonzero(is_market_row(market_ids, self.vocabulary, self.stream_name))

    def _build_marks(self):
        """Reads the file once, part by part."""
        marks = []
        for first_row in range(0, len(self.tokens), CHUNK_ROWS):
            rows = self._find_rows(first_row, min(first_row + CHUNK_ROWS, len(self.tokens)))
            first_mark = -self.message_count % MARK_SPACING        # place of the next mark, inside this part
            marks.append(rows[first_mark::MARK_SPACING])
            self.message_count += len(rows)
        self.marks = np.concatenate(marks)

    def read(self, start, count):
        """Rows of `count` messages, from the place `start`."""
        if start < 0 or start + count > self.message_count:
            raise ValueError("These messages are outside the session")
        first_mark = start // MARK_SPACING
        end_mark = -(-(start + count) // MARK_SPACING)             # rounded up
        if end_mark < len(self.marks):
            end_row = self.marks[end_mark]
        else:
            end_row = len(self.tokens)
        rows = self._find_rows(self.marks[first_mark], end_row)
        skipped = start - first_mark * MARK_SPACING
        return rows[skipped:skipped + count]

    def count_before(self, row):
        """Number of messages of the stream before a row of the file. Also the place of the first one after it."""
        if len(self.marks) == 0:
            return 0
        mark = int(np.searchsorted(self.marks, row, side="right")) - 1
        if mark < 0:
            return 0
        return mark * MARK_SPACING + len(self._find_rows(self.marks[mark], row))

    def read_all(self):
        """The complete list. Only for one day at a time: about 300 MB for an active day."""
        return self._find_rows(0, len(self.tokens))
