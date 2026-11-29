"""Read artifact-transfer observations from an ordinary GitHub Actions run and exact attempt."""

import hashlib
import io
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime
from urllib.parse import urlencode, urlsplit
from zipfile import BadZipFile, ZipFile

from examples.transfer.pipeline import filename
from .investigation import Fact, Unavailable
from .transfer import diagnose_transfer, item_fact


class StorageRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise Unavailable("Unexpected storage redirect")
        nxt = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nxt and urlsplit(req.full_url).netloc != urlsplit(newurl).netloc:
            nxt.remove_header("Authorization")
        return nxt


class ActionsAPI:
    def __init__(self, repo, budget):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII) or any(x in {".", ".."} for x in repo.split("/")):
            raise ValueError("Expected OWNER/REPO")
        self.base = "https://api.github.com/repos/" + repo + "/actions/"
        self.budget = budget
        self.headers = {"Accept": "application/vnd.github+json", "User-Agent": "ci-diagnosis-agent"}
        token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")
        if token:
            self.headers["Authorization"] = "Bearer " + token
        self.opener = urllib.request.build_opener(StorageRedirect())

    def get(self, path, limit=8 * 1024 * 1024):
        self.budget.api()
        req = urllib.request.Request(self.base + path, headers=self.headers)
        try:
            with self.opener.open(req, timeout=min(20, max(0.01, self.budget.remaining()))) as response:
                data = response.read(limit + 1)
        except urllib.error.HTTPError as exc:
            raise Unavailable(f"GitHub HTTP {exc.code}") from exc
        except (OSError, TimeoutError) as exc:
            raise Unavailable("GitHub source unavailable") from exc
        if len(data) > limit:
            raise Unavailable("GitHub response exceeds the read limit")
        return data

    def metadata(self, path):
        try:
            result = json.loads(self.get(path))
        except (UnicodeError, ValueError) as exc:
            raise Unavailable("GitHub returned invalid metadata") from exc
        if not isinstance(result, dict):
            raise Unavailable("Incomplete GitHub metadata")
        return result

    def listing(self, path, key, **query):
        items, page = [], 1
        while True:
            args = urlencode({**query, "per_page": 100, "page": page})
            batch = self.metadata(path + "?" + args)
            chunk = batch.get(key)
            if not isinstance(chunk, list) or type(batch.get("total_count")) is not int:
                raise Unavailable("Incomplete GitHub list")
            items.extend(chunk)
            if len(items) == batch["total_count"]:
                return items
            if len(chunk) != 100 or len(items) > batch["total_count"]:
                raise Unavailable("Pagination changed during the read")
            page += 1


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError
        return parsed
    except (AttributeError, ValueError) as exc:
        raise Unavailable("Missing attempt timestamp") from exc


def stage_record(log, stage):
    prefix = "CI-TRANSFER " + stage + " "
    rows = []
    for raw in log.splitlines():
        line = re.sub(r"^\d{4}-\d\d-\d\dT\S+\s+", "", raw).strip()
        if line.startswith(prefix):
            try:
                rows.append(json.loads(line[len(prefix):]))
            except ValueError as exc:
                raise Unavailable("Incomplete inventory record") from exc
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise Unavailable("A unique complete stage record is unavailable")
    return rows[0]


class ActionsTransfer:
    def __init__(self, api, repo, run, attempt, producer, consumer, archive_name, expected):
        self.api, self.run, self.expected = api, run, filename(expected)
        self.producer, self.consumer_job, self.archive_name = producer, consumer, archive_name
        self.logs, self.items = {}, {}
        latest = api.metadata(f"runs/{run}")
        last = latest.get("run_attempt")
        if type(last) is not int or latest.get("id") != run:
            raise Unavailable("Invalid workflow run metadata")
        self.attempt = last if attempt is None else attempt
        if not 1 <= self.attempt <= last:
            raise ValueError("Attempt is outside the run history")
        current = latest if self.attempt == last else api.metadata(f"runs/{run}/attempts/{self.attempt}")
        sha = current.get("head_sha")
        if (current.get("id") != run or current.get("run_attempt") != self.attempt or not sha
                or (current.get("repository") or {}).get("full_name", "").lower() != repo.lower()):
            raise Unavailable("Cannot bind the attempt to its repository and revision")
        self.since = timestamp(current.get("run_started_at"))
        self.until = None
        if self.attempt < last:
            following = api.metadata(f"runs/{run}/attempts/{self.attempt + 1}")
            self.until = timestamp(following.get("run_started_at"))
        self.jobs = api.listing(f"runs/{run}/attempts/{self.attempt}/jobs", "jobs")
        self.origin = {"profile": "artifact-transfer", "repository": repo, "run": run, "attempt": self.attempt, "sha": sha}

    def job_log(self, name):
        if name not in self.logs:
            matches = [j for j in self.jobs if j.get("name") == name and j.get("run_id") == self.run
                       and j.get("run_attempt", self.attempt) == self.attempt and j.get("head_sha") == self.origin["sha"]]
            if len(matches) != 1:
                raise Unavailable("Job missing or ambiguous in this attempt: " + name)
            path = f"jobs/{matches[0]['id']}/logs"
            self.logs[name] = self.api.get(path).decode("utf-8-sig", errors="replace"), path
        return self.logs[name]

    def consumer(self):
        log, ref = self.job_log(self.consumer_job)
        try:
            row = stage_record(log, "consume")
        except Unavailable:
            # A standard JVM diagnostic supplies the symptom and requested filename, but no receipt inventory.
            names = {m.group(1) for m in re.finditer(r"(?m)Error: Unable to access jarfile ([^\s/]+\.jar)\s*$", log)}
            if len(names) != 1:
                raise
            row = {"status": "missing", "requested": names.pop()}
        if row.get("status") not in {"missing", "passed", "invalid"}:
            raise Unavailable("Missing consumer result")
        try:
            filename(row.get("requested"))
        except ValueError as exc:
            raise Unavailable("Missing consumer filename") from exc
        return row, ref

    def archive_item(self):
        archives = self.api.listing(f"runs/{self.run}/artifacts", "artifacts", name=self.archive_name)
        matches = []
        for a in archives:
            if a.get("name") != self.archive_name:
                continue
            when = timestamp(a.get("created_at"))
            origin = a.get("workflow_run")
            if origin and (origin.get("id") != self.run or origin.get("head_sha") != self.origin["sha"]):
                continue
            if when >= self.since and (self.until is None or when < self.until):
                matches.append(a)
        if len(matches) != 1 or matches[0].get("expired"):
            raise Unavailable("Archive missing, expired or ambiguous in this attempt")
        meta = matches[0]
        ref = f"artifacts/{meta['id']}/zip"
        data = self.api.get(ref)
        if meta.get("digest") and meta["digest"] != "sha256:" + hashlib.sha256(data).hexdigest():
            raise Unavailable("Archive digest differs from GitHub metadata")
        try:
            with ZipFile(io.BytesIO(data)) as z:
                entries = [f for f in z.infolist() if f.filename == self.expected and not f.is_dir()]
                if not entries:
                    return Fact("no", ref, "complete ZIP directory")
                if len(entries) != 1 or entries[0].file_size > 8 * 1024 * 1024:
                    raise Unavailable("Ambiguous or oversized archive entry")
                with z.open(entries[0]) as entry:
                    payload = entry.read(8 * 1024 * 1024 + 1)
                if len(payload) != entries[0].file_size:
                    raise Unavailable("Incomplete archive entry")
                return Fact("yes", ref, hashlib.sha256(payload).hexdigest())
        except (BadZipFile, RuntimeError, NotImplementedError) as exc:
            raise Unavailable("Unreadable artifact ZIP") from exc

    def item(self, key):
        if key not in self.items:
            try:
                if key == "published":
                    fact = self.archive_item()
                else:
                    if key == "received":
                        row, ref = self.consumer()
                    else:
                        log, ref = self.job_log(self.producer)
                        row = stage_record(log, "produce")
                    fact = item_fact(row.get("inventory"), self.expected, ref)
            except Unavailable as error:
                fact = Fact(None, key, str(error))
            self.items[key] = fact
        return self.items[key]


def investigate_run(repo, run, attempt, producer, consumer, archive, expected, budget, policy, adviser=None):
    if run < 1:
        raise ValueError("Expected a positive run ID")
    try:
        source = ActionsTransfer(ActionsAPI(repo, budget), repo, run, attempt, producer, consumer, archive, expected)
        result = diagnose_transfer(source, expected, budget, policy, adviser)
        if result["status"] == "healthy":
            result["status"] = "handoff_passed"
    except Unavailable as error:
        status = "budget_exhausted" if "budget exhausted" in str(error) else "insufficient_evidence"
        result = {"status": status, "reason": str(error), "context": {"repository": repo, "run": run, "attempt": attempt}}
    result["usage"] = budget.usage()
    return result
