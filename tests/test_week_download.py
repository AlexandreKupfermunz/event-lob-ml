"""Tests of the purchase of a week, with a fake Databento. No network, no money."""

import hashlib
import importlib.util
import pathlib

import pytest
import yaml

from src.calendars.weeks import find_week
from src.ingestion.databento_download import append_to_manifest, make_manifest_row, save_job
from src.ingestion.spending import check_budget, find_spending
from src.ingestion.week_download import HERE, NEW, PAID, WeekDownload

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((PROJECT_ROOT / "configs/downloads/full_period_weeks.yaml").read_text(encoding="utf-8"))
WEEKS = yaml.safe_load((PROJECT_ROOT / "configs/weeks.yaml").read_text(encoding="utf-8"))
WEEK = find_week(WEEKS, "2026-01-11")
PRICES = {"definition": 0.0, "mbo": 7.0}


class FakeDatabento:
    """Metadata and batch of a fake account. Each submitted job is billed."""

    def __init__(self):
        self.metadata = self
        self.batch = self
        self.jobs = {}
        self.cut_after_submit = False
        self.cut_during_download = False

    def get_cost(self, schema, **request):
        return PRICES[schema]

    def get_billable_size(self, **request):
        return 1000

    def get_record_count(self, **request):
        return 5

    def get_dataset_condition(self, dataset, start_date, end_date):
        return [{"date": "2026-01-{:02d}".format(day), "condition": "available"} for day in range(11, 17)]

    def submit_job(self, dataset, schema, symbols, start, end, **settings):
        job_id = "JOB-" + str(len(self.jobs) + 1)
        self.jobs[job_id] = {
            "id": job_id, "dataset": dataset, "schema": schema, "symbols": ",".join(symbols),
            "start": start.replace("Z", ".000000000Z"), "end": end.replace("Z", ".000000000Z"),
            "encoding": settings["encoding"], "compression": settings["compression"],
            "split_duration": settings["split_duration"], "state": "done", "cost_usd": PRICES[schema]}
        if self.cut_after_submit:
            self.cut_after_submit = False
            raise ConnectionError("the answer is lost")
        return {"id": job_id}

    def list_jobs(self, states):
        return [{"id": job["id"], "state": job["state"]} for job in self.jobs.values()]

    def get_job_details(self, job_id):
        return self.jobs[job_id]

    def list_files(self, job_id):
        return [{"filename": "data.dbn.zst", "hash": "sha256:" + hashlib.sha256(job_id.encode()).hexdigest()}]

    def download(self, job_id, output_dir, filename_to_download):
        if self.cut_during_download and self.jobs[job_id]["schema"] == "mbo":
            self.cut_during_download = False
            raise ConnectionError("network cut")
        path = pathlib.Path(output_dir) / job_id / filename_to_download
        path.parent.mkdir(parents=True)
        path.write_bytes(job_id.encode())
        return [path]


def open_week(client, raw_root, week=WEEK):
    """The state of the week, as at the start of the script."""
    spent, jobs = find_spending(client, raw_root)
    return WeekDownload(client, CONFIG, week, raw_root, jobs), spent


def test_a_week_is_bought_once(tmp_path):
    """4 files, then nothing to do. The price is the one of the new files."""
    client = FakeDatabento()
    download, spent = open_week(client, tmp_path)
    assert [request.state for request in download.files] == [NEW] * 4
    assert [request.contract for request in download.files] == ["NQH6", "NQH6", "ESH6", "ESH6"]
    assert (spent, download.price()) == (0, 14.0)
    assert len(client.jobs) == 0
    download.download()
    download, spent = open_week(client, tmp_path)
    assert download.is_complete()
    assert (spent, download.price(), len(client.jobs)) == (14.0, 0, 4)
    names = sorted(path.name for path in (tmp_path / "databento/GLBX.MDP3/mbo/NQH6").glob("*.dbn.zst"))
    assert names == ["20260111T0000_20260116T2230.dbn.zst"]


@pytest.mark.parametrize("problem", ["cut_after_submit", "cut_during_download"])
def test_a_cut_never_pays_twice(tmp_path, problem):
    """Even if the answer of Databento is lost just after the purchase."""
    client = FakeDatabento()
    setattr(client, problem, True)
    download, _ = open_week(client, tmp_path)
    with pytest.raises(ConnectionError):
        download.download()
    paid_before = len(client.jobs)
    assert paid_before in [1, 2]
    download, spent = open_week(client, tmp_path)
    assert PAID in [request.state for request in download.files]
    assert spent + download.price() == 14.0
    download.download()
    download, spent = open_week(client, tmp_path)
    assert (download.is_complete(), spent, len(client.jobs)) == (True, 14.0, 4)


def test_a_file_without_its_line_is_not_paid_again(tmp_path):
    """Stopped between the download and the MANIFEST."""
    client = FakeDatabento()
    download, _ = open_week(client, tmp_path)
    download.download()
    manifest = tmp_path / "MANIFEST.csv"
    manifest.write_text("".join(manifest.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
    download, spent = open_week(client, tmp_path)
    assert [request.state for request in download.files] == [HERE, HERE, HERE, PAID]
    download.download()
    assert open_week(client, tmp_path)[0].is_complete()
    assert (spent, len(client.jobs)) == (14.0, 4)


def test_spending_counts_the_web_site_and_the_repo(tmp_path):
    """A job bought on the web site, an old file of the repo, and a job that has no price yet."""
    client = FakeDatabento()
    client.submit_job("GLBX.MDP3", "mbo", ["CLH6"], "2026-01-11T00:00:00Z", "2026-01-12T00:00:00Z",
                      encoding="csv", compression="zstd", split_duration="day")
    old_path = tmp_path / "databento/GLBX.MDP3/mbo/NQH5/20250202T0000_20250207T2200.dbn.zst"
    old_path.parent.mkdir(parents=True)
    old_path.write_bytes(b"old")
    append_to_manifest(tmp_path / "MANIFEST.csv", make_manifest_row(
        "GLBX.MDP3", "mbo", ["NQH5"], "2025-02-02T00:00:00Z", "2025-02-07T22:00:00Z", old_path, 7.43))
    save_job(old_path.with_name(old_path.name + ".job.json"), "JOB-OLD")
    assert find_spending(client, tmp_path)[0] == pytest.approx(7.0 + 7.43)
    client.jobs["JOB-9"] = dict(client.jobs["JOB-1"], id="JOB-9", cost_usd=None, state="processing")
    save_job(tmp_path / "databento/GLBX.MDP3/mbo/NQM5/x.dbn.zst.job.json", "JOB-9", 3.0)
    assert find_spending(client, tmp_path)[0] == pytest.approx(7.0 + 7.43 + 3.0)


def test_budget():
    """The credits, then the personal money only with the option, and never more."""
    budget = {"credits_usd": 125, "personal_budget_usd": 100}
    check_budget(budget, 13.26, 111.74, False)
    with pytest.raises(ValueError, match="above the credits"):
        check_budget(budget, 13.26, 111.75, False)
    check_budget(budget, 124.43, 43.12, True)
    with pytest.raises(ValueError, match="personal budget"):
        check_budget(budget, 200, 25.01, True)


def test_the_final_test_is_never_bought(tmp_path):
    """No option exists."""
    with pytest.raises(ValueError, match="final test"):
        WeekDownload(FakeDatabento(), CONFIG, find_week(WEEKS, "2026-07-26"), tmp_path, [])


@pytest.mark.parametrize("answer, job_count", [("no", 0), ("", 0), ("yes", 4)])
def test_only_yes_buys(tmp_path, monkeypatch, capsys, answer, job_count):
    """The script itself, with the price, the credits and the days shown before the question."""
    spec = importlib.util.spec_from_file_location("download_week", PROJECT_ROOT / "scripts/download_week.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    client = FakeDatabento()
    monkeypatch.setattr(script, "RAW_ROOT", tmp_path)
    normal_load = script.load_yaml
    budget = {"credits_usd": 125, "personal_budget_usd": 100}       # fixed here: the real budget can change

    def load_with_fixed_budget(name):
        if name == "budget.yaml":
            return budget
        return normal_load(name)

    monkeypatch.setattr(script, "load_yaml", load_with_fixed_budget)
    monkeypatch.setattr("builtins.input", lambda text: answer)
    script.run(WEEK, False, client)
    text = capsys.readouterr().out
    assert "This week:           $14.00" in text
    assert "Credits left after:  $111.00" in text
    assert "Days with a problem: none" in text
    assert len(client.jobs) == job_count
