import hashlib
import io
import json
from zipfile import ZipFile

import pytest

from ci_agent.actions_transfer import ActionsAPI, ActionsTransfer, stage_record
from ci_agent.investigation import Budget, Unavailable
from ci_agent.transfer import diagnose_transfer


def archive(payload):
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        for name, value in payload.items():
            z.writestr(name, value)
    return data.getvalue()


class RecordedActions:
    def __init__(self):
        self.sha = "a" * 40
        self.blob = archive({"service.jar": b"jar"})
        self.digest = hashlib.sha256(b"jar").hexdigest()
        self.current = {"id": 71, "run_attempt": 2, "repository": {"full_name": "u/r"},
                        "head_sha": self.sha, "run_started_at": "2026-01-02T10:05:00Z"}
        self.payload = [{"id": 91, "name": "bundle", "created_at": "2026-01-01T10:06:00Z", "expired": False},
                        {"id": 92, "name": "bundle", "created_at": "2026-01-02T10:06:00Z", "expired": False}]
        self.log_reads = []

    def metadata(self, path):
        if path == "runs/71/attempts/1":
            return {**self.current, "run_attempt": 1, "run_started_at": "2026-01-01T10:05:00Z"}
        assert path in {"runs/71", "runs/71/attempts/2"}
        return self.current

    def listing(self, path, key, **query):
        if key == "artifacts":
            return self.payload
        assert path.startswith("runs/71/attempts/")
        return [{"id": i, "name": name, "run_id": 71, "head_sha": self.sha} for i, name in [(1,"Build"),(2,"Consume")]]

    def get(self, path):
        self.log_reads.append(path)
        if path == "jobs/1/logs":
            return ('CI-TRANSFER produce '+json.dumps({"inventory": {"service.jar":self.digest}})).encode()
        if path == "jobs/2/logs":
            row = {"status":"missing","requested":"old.jar","inventory":{"service.jar":self.digest}}
            return ('2026-01-01T10:10:00.1234567Z CI-TRANSFER consume '+json.dumps(row)).encode()
        if path == "artifacts/91/zip":
            return self.blob
        raise AssertionError("Unexpected or cross-attempt request: " + path)


def test_selects_exact_attempt_reads_sources_lazily_and_binds_bytes():
    api = RecordedActions()
    source = ActionsTransfer(api, "u/r", 71, 1, "Build", "Consume", "bundle", "service.jar")
    d = diagnose_transfer(source, "service.jar", Budget(), "adaptive")
    assert d["diagnosis"]["key"] == "stale_name" and d["context"]["attempt"] == 1
    assert api.log_reads == ["jobs/2/logs", "artifacts/91/zip"]
    assert d["observations"]["received"]["detail"] == d["observations"]["published"]["detail"] == api.digest


@pytest.mark.parametrize("fault", ["expired", "ambiguous", "wrong_digest", "damaged_zip", "wrong_sha"])
def test_missing_untrustworthy_or_ambiguous_archive_is_unknown(fault):
    api = RecordedActions()
    if fault == "expired":
        api.payload[0]["expired"] = True
    elif fault == "ambiguous":
        api.payload.append(dict(api.payload[0],id=95))
    elif fault == "wrong_digest":
        api.payload[0]["digest"] = "sha256:" + "0" * 64
    elif fault == "wrong_sha":
        api.payload[0]["workflow_run"] = {"id":71,"head_sha":"old"}
    else:
        api.blob = b"unfinished zip"
    source = ActionsTransfer(api, "u/r", 71, 1, "Build", "Consume", "bundle", "service.jar")
    d = diagnose_transfer(source, "service.jar", Budget(), "adaptive")
    assert d["diagnosis"] is None and d["observations"]["published"]["value"] is None
    assert api.log_reads.count("artifacts/91/zip") <= 1


def test_partial_inventory_and_duplicate_records_are_unknown():
    with pytest.raises(Unavailable):
        stage_record('CI-TRANSFER produce {}\nCI-TRANSFER produce {}','produce')


def test_ordinary_java_error_supplies_symptom_but_not_a_receipt_inventory(monkeypatch):
    api = RecordedActions()
    fetch = api.get

    def job(path):
        if path == "jobs/2/logs":
            return b"Error: Unable to access jarfile old.jar\n"
        return fetch(path)

    monkeypatch.setattr(api, "get", job)
    source = ActionsTransfer(api, "u/r", 71, 1, "Build", "Consume", "bundle", "service.jar")
    result = diagnose_transfer(source, "service.jar", Budget(), "adaptive")
    assert result["context"]["symptom"] == "missing"
    assert result["status"] == "insufficient_evidence" and result["diagnosis"] is None
    assert result["observations"]["received"]["value"] is None


def test_walks_all_pages_and_counts_api_requests(monkeypatch):
    api = ActionsAPI("u/r", Budget(max_api_calls=2))
    pages = {"1":[{"n":i} for i in range(100)],"2":[{"n":100}]}
    def fetch(path):
        api.budget.api()
        return {"jobs":pages[path.rsplit("page=",1)[1]],"total_count":101}
    monkeypatch.setattr(api, "metadata", fetch)
    assert len(api.listing("runs/1/attempts/1/jobs","jobs")) == 101
    with pytest.raises(Unavailable,match="budget"):
        api.listing("runs/1/attempts/1/jobs","jobs")
