"""From the raw files of one week to its tokens: normalization, books, merge, tokens.

Each stage uses the code of the prototype week. A stage that is complete is not done again.
A stage with a failed check stops the run: the next stages never use its files.
"""

import time

from src.book import validation_report
from src.book.book_run import run_sessions
from src.calendars.weeks import FINAL_TEST
from src.events import merge_report
from src.events.merge_run import merge_session
from src.normalization import quality_report
from src.normalization.normalize_run import normalize_file
from src.pipeline.stage_marker import StageMarker
from src.pipeline.week_paths import MBO, QUEUE, STATES, WeekPaths
from src.tokenizer.token_run import write_session_tokens
from src.tokenizer.vocabulary import load_vocabulary, vocabulary_fingerprint

TOKEN_ENDINGS = [".tokens.npy", ".times.npy", ".json"]


class FailedCheck(Exception):
    """A check of the data failed. The report says which one."""


class WeekRun:
    """All the stages of one week."""

    def __init__(self, config, week, root, may_overwrite=False, may_open_final_test=False):
        if week.role == FINAL_TEST and not may_open_final_test:
            raise ValueError("This week is in the final test: it is not opened before phase 11")
        self.config = config
        self.week = week
        self.root = root
        self.may_overwrite = may_overwrite
        self.paths = WeekPaths(root, config, week)

    def run(self):
        """Every stage, in order."""
        for market, contract in self.week.contracts.items():
            self.normalize(market, contract)
        for contract in self.week.contracts.values():
            self.build_book(contract)
        self.merge()
        self.write_tokens()

    def _run_stage(self, name, settings, inputs, outputs, work):
        """Does the work of a stage, except if it is already complete."""
        marker = StageMarker(self.paths.marker_folder(), name)
        if marker.is_done(settings, inputs, outputs):
            print(name + ": already done", flush=True)
            return
        # Files of a stage that never started were written by another script: never replaced in silence.
        existing = [path for path in outputs if path.exists()]
        if not marker.was_started() and len(existing) > 0 and not self.may_overwrite:
            raise FileExistsError(name + ": " + str(len(existing)) + " files already exist, for example "
                                  + str(existing[0]) + ". Add --overwrite to build them again.")
        print(name + ": starts", flush=True)
        start_time = time.time()
        marker.start()
        work()
        marker.write(settings, inputs, outputs)
        print(name + ": done in", round(time.time() - start_time), "seconds", flush=True)

    def _finished_at(self, stage_names):
        """The previous stages, as inputs. If one of them is done again, this one too."""
        folder = self.paths.marker_folder()
        return {name: StageMarker(folder, name).finished_at() for name in stage_names}

    def _write_report(self, name, text, problems):
        """Writes the report first, then stops if there is a problem."""
        path = self.paths.report(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if len(problems) > 0:
            raise FailedCheck(name + ": " + "; ".join(problems) + ". Report: " + str(path))

    def normalize(self, market, contract):
        """Raw file -> one file of messages per session."""
        mbo_path = self.paths.raw_file("mbo", contract)
        definition_path = self.paths.raw_file("definition", contract)
        folder = self.paths.market_folder(contract, MBO)
        settings = dict(self.config["normalization"], venue=self.config["venue"], product=market, symbol=contract)
        inputs = {path.parent.parent.name: [path.name, path.stat().st_size] for path in [mbo_path, definition_path]}
        name = "normalize_" + contract

        def work():
            qualities, skipped_rows = normalize_file(
                dict(settings, mbo_path=mbo_path, definition_path=definition_path, output_dir=folder), self.root)
            problems = [quality.session.session_date.isoformat() + " " + text
                        for quality in qualities for text in quality.problems()]
            sessions = [quality.session.session_date.isoformat() for quality in qualities]
            if sessions != self.week.session_names:
                problems.append("sessions found: " + ", ".join(sessions))
            self._write_report("quality_" + contract, quality_report.build_report(
                contract, qualities, settings["quality"], skipped_rows), problems)

        self._run_stage(name, settings, inputs, self.paths.session_files(folder), work)

    def build_book(self, contract):
        """Messages -> book states and queue positions."""
        input_folder = self.paths.market_folder(contract, MBO)
        settings = dict(self.config["book"], symbol=contract)
        folders = {"state_dir": self.paths.market_folder(contract, STATES),
                   "queue_dir": self.paths.market_folder(contract, QUEUE)}
        outputs = [path for folder in folders.values() for path in self.paths.session_files(folder)]
        name = "book_" + contract

        def work():
            for folder in folders.values():
                (self.root / folder).mkdir(parents=True, exist_ok=True)
            results = run_sessions(dict(settings, **folders), self.paths.session_files(input_folder), True, self.root)
            problems = [result.session_date + " " + text for result in results for text in result.problems()]
            self._write_report(name, validation_report.build_report(
                contract, results, settings["ofi_window_seconds"]), problems)

        self._run_stage(name, settings, self._finished_at(["normalize_" + contract]), outputs, work)

    def merge(self):
        """The two markets -> one stream."""
        contracts = list(self.week.contracts.values())
        folder = self.paths.merged_folder()
        settings = dict(self.config["merge"], markets=[
            {"name": market.lower(), "symbol": contract, "input_dir": self.config["interim_dir"] + "/" + contract}
            for market, contract in self.week.contracts.items()])

        def work():
            summaries = []
            for session_name in self.week.session_names:
                summary = merge_session(dict(settings, output_dir=folder), session_name + ".parquet", self.root)
                summaries.append(summary)
                print(session_name, "{:,}".format(summary.checks.row_count), "rows, problems:",
                      summary.checks.problem_count(), flush=True)
            problems = [summary.session_date + " " + str(summary.checks.problem_count()) + " problems"
                        for summary in summaries if summary.checks.problem_count() > 0]
            self._write_report("merge", merge_report.build_report(contracts, summaries), problems)

        inputs = self._finished_at(["book_" + contract for contract in contracts])
        self._run_stage("merge", settings, inputs, self.paths.session_files(folder), work)

    def write_tokens(self):
        """Merged stream -> tokens, with a vocabulary that already exists."""
        vocabulary_path = self.root / self.config["vocabulary_path"]
        vocabulary = load_vocabulary(vocabulary_path)
        version = vocabulary.content["version"]
        folder = self.paths.tokens_folder(version)
        settings = {
            "vocabulary_path": self.config["vocabulary_path"], "merged_dir": self.paths.merged_folder(),
            "output_dir": folder, "vocabulary_sha256": vocabulary_fingerprint(vocabulary_path),
            "markets": [{"name": market, "symbol": contract, "merged_name": market.lower(),
                         "state_dir": self.paths.market_folder(contract, STATES)}
                        for market, contract in self.week.contracts.items()]}
        outputs = [path for ending in TOKEN_ENDINGS for path in self.paths.session_files(folder, ending)]

        def work():
            for session_name in self.week.session_names:
                counts = write_session_tokens(settings, session_name, vocabulary, self.root)
                print(session_name, "{:,}".format(int(counts["market"].sum()) + 1), "tokens", flush=True)

        self._run_stage("tokens_" + version, settings, self._finished_at(["merge"]), outputs, work)
