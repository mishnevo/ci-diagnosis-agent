"""Only synthetic local Actions responses. No API credentials, downloads or model calls."""
import hashlib
import io
import json
from zipfile import ZipFile

import pytest

from ci_agent.actions_transfer import ActionsAPI
from ci_agent.open_sources import clean
from experiments import capture_actions

SHA = "a" * 40
SCOPE = {"repository": "owner/demo", "run": 71, "attempt": 1, "sha": SHA}


@pytest.fixture
def capture(tmp_path, monkeypatch):
    folder = tmp_path / "capture"
    args = ["--repo", "owner/demo", "--sha", SHA, "--run", "71", "--attempt", "1",
            "--job", "build=22", "--job", "test=24", "--out", str(folder)]
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("build.zip", b"fixture")
    blob = archive.getvalue()
    latest = {"id": 71, "path": ".github/workflows/ci.yml", "head_sha": SHA, "run_attempt": 2, "repository": {"full_name": "owner/demo"},
              "run_started_at": "2026-01-02T10:00:00Z"}
    first = {**latest, "run_attempt": 1, "run_started_at": "2026-01-01T10:00:00Z"}
    jobs = [{"id": job_id, "run_id": 71, "head_sha": SHA, "run_attempt": 1, "status": "completed"}
            for job_id in (22, 24)]
    jobs[0]["conclusion"], jobs[1]["conclusion"] = "success", "failure"
    artifact = {"id": 35, "name": "output", "expired": False, "created_at": "2026-01-01T10:06:00Z",
                "workflow_run": {"id": 71, "head_sha": SHA}, "digest": "sha256:" + hashlib.sha256(blob).hexdigest()}
    responses = {
        "runs/71": latest, "runs/71/attempts/1": first, "runs/71/attempts/2": latest,
        "runs/71/attempts/1/jobs?per_page=100&page=1": {"total_count": len(jobs), "jobs": jobs},
        "runs/71/artifacts?per_page=100&page=1": {"total_count": 1, "artifacts": [artifact]},
        "jobs/22/logs": b"2026-01-01T10:06:05Z Artifact output successfully finalized. Artifact ID 35\n",
        "jobs/24/logs": b"Authorization: Bearer synthetic-secret\nBuild failed.\n",
        "artifacts/35/zip": blob,
    }
    reads = []

    def fetch(api, path):
        api.budget.api()
        reads.append(path)
        data = responses[path]
        return data if isinstance(data, bytes) else json.dumps(data).encode()

    monkeypatch.setattr(ActionsAPI, "get", fetch)
    return folder, args, responses, reads


def test_private_replayable_evidence_binds_completed_jobs_and_archive(capture, capsys):
    folder, args, responses, reads = capture
    assert capture_actions.main([*args, "--artifact", "build=35"]) == 0
    data = json.loads((folder / "evidence.json").read_text())
    assert data.keys() == {"version", "scope", "jobs", "artifacts", "workflow"}
    assert data["workflow"] == ".github/workflows/ci.yml"
    assert data["jobs"]["test"]["conclusion"] == "failure"
    assert data["version"] == 1 and data["scope"] == SCOPE
    assert set(data["jobs"]) == {"build", "test"} and set(data["artifacts"]) == {"output"}
    for record, identifier, path in [(data["jobs"]["test"], 24, "jobs/24.log"),
                                     (data["jobs"]["build"], 22, "jobs/22.log"),
                                     (data["artifacts"]["output"], 35, "artifacts/35.zip")]:
        assert record["id"] == identifier and record["scope"] == SCOPE and record["path"] == path
        assert record["sha256"] == hashlib.sha256((folder / path).read_bytes()).hexdigest()
    assert data["artifacts"]["output"]["job"] == "build"
    assert (folder / "artifacts/35.zip").read_bytes() == responses["artifacts/35/zip"]
    assert (folder / "jobs/24.log").read_text() == clean(responses["jobs/24/logs"].decode())
    assert "synthetic-secret" not in (folder / "jobs/24.log").read_text() + capsys.readouterr().out
    assert all(not (p.stat().st_mode & 0o077) for p in (folder, *folder.rglob("*")))
    assert reads.count("artifacts/35/zip") == 1


def test_logs_only_skip_catalog_and_never_overwrite_an_existing_directory(capture):
    folder, args, responses, reads = capture
    assert capture_actions.main(args) == 0
    assert not any("artifact" in name for name in reads)
    assert json.loads((folder / "evidence.json").read_text())["artifacts"] == {}
    reads.clear()
    with pytest.raises(SystemExit):
        capture_actions.main(args)
    assert not reads and (folder / "jobs/22.log").read_bytes() == responses["jobs/22/logs"]


@pytest.mark.parametrize("args_extra", [
    ["--job", "other=22"], ["--job", "build=12"], ["--job", "../a=100"], ["--job", "build=0"],
    ["--artifact", "other=35"], ["--artifact", "test=35", "--artifact", "build=35"],
    ["--sha", "a" * 39], ["--run", "0"], ["--attempt", "0"],
])
def test_bad_input_never_sends_request(capture, args_extra):
    folder, args, _, reads = capture
    with pytest.raises(SystemExit):
        capture_actions.main(args + args_extra)
    assert not reads and not folder.exists()


@pytest.mark.parametrize("fault", [
    "repository", "attempt", "commit", "job_id", "job_attempt", "job_run", "job_sha", "running", "empty",
    "artifact_commit", "artifact_run", "artifact_attempt", "next_attempt", "expired", "missing_digest",
    "wrong_digest", "wrong_producer", "corrupt_zip", "wrong_name",
])
def test_incomplete_or_unbound_capture_not_published(capture, fault, capsys):
    folder, args, responses, reads = capture
    run = responses["runs/71/attempts/1"]
    job = responses["runs/71/attempts/1/jobs?per_page=100&page=1"]["jobs"][0]
    meta = responses["runs/71/artifacts?per_page=100&page=1"]["artifacts"][0]
    changes = {
        "repository": (run, {"repository": {"full_name": "other/repo"}}),
        "attempt": (run, {"run_attempt": 2}), "commit": (run, {"head_sha": "d" * 40}),
        "job_id": (job, {"id": 11}), "job_attempt": (job, {"run_attempt": 2}),
        "job_run": (job, {"run_id": 99}), "job_sha": (job, {"head_sha": "f" * 40}),
        "running": (job, {"status": "in_progress"}), "empty": (responses, {"jobs/22/logs": b""}),
        "artifact_commit": (meta["workflow_run"], {"head_sha": "c" * 40}),
        "artifact_run": (meta["workflow_run"], {"id": 88}), "artifact_attempt": (meta["workflow_run"], {"run_attempt": 2}),
        "next_attempt": (meta, {"created_at": "2026-01-02T10:00:00Z"}), "expired": (meta, {"expired": True}),
        "missing_digest": (meta, {"digest": None}), "wrong_digest": (meta, {"digest": "sha256:" + "f" * 64}),
        "wrong_producer": (responses, {"jobs/22/logs": b"Artifact output successfully finalized. Artifact ID 36"}),
        "wrong_name": (meta, {"name": "other"}),
    }
    if fault == "corrupt_zip":
        responses["artifacts/35/zip"] = b"invalid"
        meta["digest"] = "sha256:" + hashlib.sha256(b"invalid").hexdigest()
    else:
        target, change = changes[fault]
        target.update(change)
    with pytest.raises(SystemExit):
        capture_actions.main([*args, "--artifact", "build=35"])
    assert not folder.exists()
    assert "synthetic-secret" not in capsys.readouterr().err
    if fault not in {"wrong_digest", "corrupt_zip"}:
        assert "artifacts/35/zip" not in reads


def test_capture_size_limit_applies_after_redaction(capture, monkeypatch):
    folder, args, _, reads = capture
    monkeypatch.setattr(capture_actions, "MAX_BLOB", 8)
    with pytest.raises(SystemExit):
        capture_actions.main(args)
    assert not folder.exists() and reads[-1] == "jobs/22/logs"


def test_interrupted_request_discards_partial_data_and_hides_provider_details(capture, monkeypatch, capsys):
    folder, args, _, _ = capture
    get = ActionsAPI.get

    def interrupt(api, path):
        if path == "jobs/24/logs":
            raise OSError("private storage URL")
        return get(api, path)

    monkeypatch.setattr(ActionsAPI, "get", interrupt)
    with pytest.raises(SystemExit):
        capture_actions.main(args)
    assert not folder.exists() and "private storage URL" not in capsys.readouterr().err
