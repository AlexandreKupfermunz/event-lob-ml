"""How much was already spent at Databento, and may we spend more?

Total = the price of every batch job of the account, also the ones bought on the web site,
      + the files of this repo that the account does not price yet (a job that was just submitted).
Not counted: streaming requests, which this project never uses. The Billing page stays the reference.
"""

import csv
import json
import pathlib

ALL_STATES = ["queued", "processing", "done", "expired"]


def file_key(path):
    """The same key for a file on two machines: schema, symbol and name."""
    return "/".join(pathlib.Path(path).parts[-3:])


def read_manifest_costs(manifest_path):
    """{file: price} of the files that are downloaded."""
    if not manifest_path.exists():
        return {}
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        return {file_key(row["path"]): float(row["estimated_cost_usd"]) for row in csv.DictReader(handle)}


def read_repo_files(raw_root):
    """{file: (job id, price)}. The billed price is used when it is known, or else the estimated one."""
    files = {key: (None, cost) for key, cost in read_manifest_costs(raw_root / "MANIFEST.csv").items()}
    for job_path in (raw_root / "databento").rglob("*.job.json"):
        job = json.loads(job_path.read_text(encoding="utf-8"))
        key = file_key(str(job_path)[:-len(".job.json")])
        cost = job.get("billed_cost_usd")
        if cost is None:
            cost = job.get("estimated_cost_usd")
        if cost is None and key in files:
            cost = files[key][1]
        if cost is None:
            raise ValueError("A job is paid but its price is unknown: " + str(job_path))
        files[key] = (job["job_id"], cost)
    return files


def read_account_jobs(client):
    """Every batch job of the account, with all its details. Free."""
    return [client.batch.get_job_details(job["id"]) for job in client.batch.list_jobs(states=ALL_STATES)]


def sum_spending(jobs, repo_files):
    """Account first, then what only the repo knows. A job without a price is not finished."""
    prices = {job["id"]: job["cost_usd"] for job in jobs if job["cost_usd"] is not None}
    total = sum(prices.values())
    for job_id, cost in repo_files.values():
        if job_id not in prices:
            total = total + cost
    return total


def find_spending(client, raw_root):
    """Returns (dollars already spent, jobs of the account)."""
    jobs = read_account_jobs(client)
    return sum_spending(jobs, read_repo_files(raw_root)), jobs


def find_same_job(jobs, dataset, schema, contract, start, end):
    """A job of the account for exactly the same data, that can still be downloaded. None if there is none.

    It happens if the network was cut just after the purchase, before the id was saved.
    """
    for job in jobs:
        is_same_data = (job["dataset"] == dataset and job["schema"] == schema and job["symbols"] == contract
                        and job["start"][:19] == start[:19] and job["end"][:19] == end[:19])
        is_same_file = (job["encoding"] == "dbn" and job["compression"] == "zstd"
                        and job["split_duration"] in ["none", None])
        if is_same_data and is_same_file and job["state"] != "expired":
            return job
    return None


def check_budget(budget, spent_usd, price_usd, may_use_personal_money):
    """Raises an error if this purchase goes above the limit."""
    limit = budget["credits_usd"]
    name = "the credits"
    if may_use_personal_money:
        limit = limit + budget["personal_budget_usd"]
        name = "the credits and the personal budget"
    total = spent_usd + price_usd
    if total > limit:
        raise ValueError("Refused: the total would be ${:.2f}, above {} (${:.2f})".format(total, name, limit))
