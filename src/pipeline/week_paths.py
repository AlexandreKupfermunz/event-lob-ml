"""Where the files of a week are. The folder comes from the contract, the file name from the session."""

import dataclasses
import pathlib

from src.calendars.weeks import Week

MBO = "mbo"
STATES = "book_state"
QUEUE = "queue_position"
FEATURES = "features"


@dataclasses.dataclass(frozen=True)
class WeekPaths:
    """Folders are relative to the repo root, as in the configs. `root` is the repo root."""

    root: pathlib.Path
    config: dict
    week: Week

    @property
    def contracts_name(self):
        """Example: NQH5_ESH5."""
        return "_".join(self.week.contracts.values())

    def raw_file(self, schema, contract):
        """The raw file of the week. Its start is in its name, its end can change."""
        folder = self.root / self.config["raw_dir"] / schema / contract
        start = self.week.name.replace("-", "") + "T0000"
        files = sorted(folder.glob(start + "_*.dbn.zst"))
        if len(files) != 1:
            raise FileNotFoundError("Expected 1 raw file that starts with {} in {}, found {}".format(
                start, folder, len(files)))
        return files[0]

    def market_folder(self, contract, kind):
        """Folder of the messages, of the book states or of the queue positions."""
        return self.config["interim_dir"] + "/" + contract + "/" + kind

    def merged_folder(self):
        """Folder of the merged stream."""
        return self.config["interim_dir"] + "/" + self.contracts_name + "/merged"

    def tokens_folder(self, version):
        """Folder of the tokens."""
        return self.config["tokens_dir"] + "/" + self.contracts_name + "/" + version

    def token_markets(self):
        """The markets, as the tokenizer wants them."""
        return [{"name": market, "symbol": contract, "merged_name": market.lower(),
                 "state_dir": self.market_folder(contract, STATES)}
                for market, contract in self.week.contracts.items()]

    def marker_folder(self):
        """Folder of the stage markers of the week."""
        return self.root / self.config["interim_dir"] / "weeks" / self.week.name

    def session_files(self, folder, ending=".parquet"):
        """The file of each session of the week in a folder."""
        return [self.root / folder / (name + ending) for name in self.week.session_names]

    def report(self, name):
        """Full path of a report of the week."""
        return self.root / self.config["reports_dir"] / self.week.name / (name + ".md")
