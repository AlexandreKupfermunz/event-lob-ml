"""The vocabulary: which number stands for which value, for every field.

A field has one or several tables. A table = one market (or all) and its groups:
    number = first_id + group
0 is [PAD] and 1 is "no value" in every field.
"""

import json
import pathlib

import numpy as np

from src.events.merged_schema import NO_VALUE
from src.ingestion.databento_download import compute_sha256
from src.tokenizer import groups
from src.tokenizer.fields import CATEGORIES, FIELD_NAMES, FIELD_ROLES, FIRST_VALUE_ID, NONE_ID

ALL_MARKETS = "all"
LARGEST_ID = 255               # the token files use one byte per field
SHARE_SCALE = 10 ** 12         # shares are added as whole numbers: 0.1% = 1,000,000,000


def list_scopes(settings, market_names):
    """Markets that have their own bounds. ALL_MARKETS alone = shared bounds."""
    if settings.get("per_market", False):
        return market_names
    return [ALL_MARKETS]


def signed_candidates(settings):
    """Candidate bounds of a field, with the negative side when the field is symmetric."""
    bounds = [int(bound) for bound in settings["bounds"]]
    if settings.get("symmetric", False):
        return groups.mirror_bounds(bounds)
    return bounds


def select_market(market, market_names, scope):
    """True for the messages of this market, or for all of them."""
    if scope == ALL_MARKETS:
        return np.ones(len(market), dtype=bool)
    return market == market_names.index(scope)


class VocabularyBuilder:
    """Counts the values of the training sessions in the candidate groups.

    The sessions are put together in weeks with `close_week`. A group is kept if it has at least
    `min_group_share` of the messages in at least one week.
    Example with a limit of 0.1%: 0.13% in a volatile week and 0.06% in a calm one. The group is kept.
    Its mean, 0.09%, would be too small. The number of messages of a week does not matter.
    Without `close_week`, all the sessions are one week (v1).
    """

    def __init__(self, config):
        self.config = config
        self.market_names = [market["name"] for market in config["markets"]]
        self.week_shares = []            # one per week: (name of the counted group, scope) -> shares
        self._start_week()

    def _start_week(self):
        """Empty counts."""
        self.counts = {}                 # (name of the counted group, scope) -> counts
        self.message_counts = np.zeros(len(self.market_names), dtype=np.int64)

    def close_week(self):
        """Counts of the week -> shares of its messages. The next sessions belong to another week."""
        shares = {}
        for (name, scope), counts in self.counts.items():
            shares[(name, scope)] = counts / self._count_messages(scope)
        self.week_shares.append(shares)
        self._start_week()

    def _counted_name(self, field):
        """Two pooled fields share the same counts."""
        return self.config["candidate_bounds"][field].get("pooled", field)

    def _count_messages(self, scope):
        """Messages of one market, or of all of them, in the current week."""
        if scope == ALL_MARKETS:
            message_count = self.message_counts.sum()
        else:
            message_count = self.message_counts[self.market_names.index(scope)]
        if message_count == 0:
            raise ValueError("No message in this week: " + scope)
        return message_count

    def add_messages(self, market):
        """Counts the messages of each market."""
        self.message_counts += np.bincount(market, minlength=len(self.market_names))

    def add_field(self, field, values, market):
        """Adds the raw values of one training session."""
        if field not in self.config["candidate_bounds"]:
            return
        settings = self.config["candidate_bounds"][field]
        candidates = signed_candidates(settings)
        is_known = values != NO_VALUE
        for scope in list_scopes(settings, self.market_names):
            is_used = is_known & select_market(market, self.market_names, scope)
            key = (self._counted_name(field), scope)
            counts = groups.count_groups(candidates, values[is_used])
            self.counts[key] = self.counts.get(key, 0) + counts

    def _pooled_count(self, field):
        """How many fields are counted together with this one. 1 = alone."""
        name = self._counted_name(field)
        pooled_count = 0
        for other in self.config["candidate_bounds"]:
            if self._counted_name(other) == name:
                pooled_count = pooled_count + 1
        return pooled_count

    def candidate_shares(self, field, scope):
        """Share of the messages in each candidate group: array [week, group]."""
        key = (self._counted_name(field), scope)
        return np.array([shares[key] for shares in self.week_shares]) / self._pooled_count(field)

    def _fit_bounds(self, field, scope):
        """Final bounds of one table."""
        settings = self.config["candidate_bounds"][field]
        bounds = [int(bound) for bound in settings["bounds"]]
        counts = np.rint(self.candidate_shares(field, scope) * SHARE_SCALE).astype(np.int64)
        min_count = self.config["min_group_share"] * SHARE_SCALE
        if settings.get("symmetric", False):
            return groups.mirror_bounds(groups.merge_mirrored_groups(bounds, counts, min_count))
        return groups.merge_small_groups(bounds, counts, min_count)

    def _build_numeric_field(self, field):
        """Tables of a field made of groups."""
        tables = []
        next_id = FIRST_VALUE_ID
        for scope in list_scopes(self.config["candidate_bounds"][field], self.market_names):
            bounds = self._fit_bounds(field, scope)
            tables.append({"market": scope, "first_id": next_id, "upper_bounds": bounds})
            next_id = next_id + len(bounds) + 1
        return {"role": FIELD_ROLES[field], "id_count": next_id, "tables": tables}

    def build(self):
        """Returns the finished vocabulary."""
        if self.message_counts.sum() > 0:
            self.close_week()
        fields = {}
        for field in FIELD_NAMES:
            if field in self.config["candidate_bounds"]:
                fields[field] = self._build_numeric_field(field)
            else:
                if field == "market":
                    categories = self.market_names
                else:
                    categories = CATEGORIES[field]
                fields[field] = {
                    "role": FIELD_ROLES[field], "id_count": FIRST_VALUE_ID + len(categories),
                    "categories": categories,
                }
        for field, description in fields.items():
            if description["id_count"] - 1 > LARGEST_ID:
                raise ValueError("Too many numbers for one byte: " + field)
        content = {
            "version": self.config["version"],
            "training_sessions": self.config["training_sessions"],
            "min_group_share": self.config["min_group_share"],
            "market_names": self.market_names,
            "fields": fields,
        }
        if "training_weeks" in self.config:
            content["training_weeks"] = self.config["training_weeks"]      # a group is kept if one week is enough
        return Vocabulary(content)


class Vocabulary:
    """Turns raw values into numbers, and numbers into groups."""

    def __init__(self, content):
        self.content = content
        self.fields = content["fields"]
        self.market_names = content["market_names"]

    def id_count(self, field):
        """Numbers of a field, with [PAD] and "no value"."""
        return self.fields[field]["id_count"]

    def category_id(self, field, name):
        """Number of a category."""
        return FIRST_VALUE_ID + self.fields[field]["categories"].index(name)

    def encode(self, field, values, market):
        """Raw values -> numbers. `market`: place of the market of each message."""
        description = self.fields[field]
        ids = np.full(len(values), NONE_ID, dtype=np.uint8)
        is_known = values != NO_VALUE
        if "categories" in description:
            ids[is_known] = FIRST_VALUE_ID + values[is_known]
            return ids
        for table in description["tables"]:
            is_used = is_known & select_market(market, self.market_names, table["market"])
            ids[is_used] = table["first_id"] + groups.find_groups(table["upper_bounds"], values[is_used])
        return ids

    def describe_id(self, field, number):
        """Returns (market, lowest value, highest value) of a group. None = open side."""
        for table in self.fields[field]["tables"]:
            group = number - table["first_id"]
            bounds = table["upper_bounds"]
            if 0 <= group <= len(bounds):
                lowest = None
                highest = None
                if group > 0:
                    lowest = bounds[group - 1] + 1
                if group < len(bounds):
                    highest = bounds[group]
                return table["market"], lowest, highest
        raise ValueError("Not a group of " + field + ": " + str(number))


def load_vocabulary(path):
    """Reads a vocabulary file."""
    with open(path, "r", encoding="utf-8") as handle:
        return Vocabulary(json.load(handle))


def save_vocabulary(vocabulary, path, may_replace=False):
    """Writes the vocabulary. A version that exists is never replaced by another content, except a draft."""
    path = pathlib.Path(path)
    if path.exists() and not may_replace:
        if load_vocabulary(path).content != vocabulary.content:
            raise ValueError("This version already exists with other groups, change the version: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocabulary.content, indent=1) + "\n", encoding="utf-8")


def vocabulary_fingerprint(path):
    """sha256 of the vocabulary file. It is written next to the tokens."""
    return compute_sha256(path)
