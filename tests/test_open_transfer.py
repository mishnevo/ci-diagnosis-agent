import hashlib
import json
import subprocess
import sys

import pytest

from ci_agent.check_evidence import collect_evidence
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Evidence, Revision
from ci_agent.open_verify import Contract
from examples.transfer.pipeline import stage
from experiments import open_transfer
from experiments.open_pilot import git


@pytest.fixture(scope="module")
def incidents(tmp_path_factory):
    root = tmp_path_factory.mktemp("transfer") / "incidents"
    subprocess.run([sys.executable, "-m", "experiments.open_transfer", "--out", str(root)],
                   check=True, timeout=30)
    assert sorted(p.name for p in root.iterdir()) == ["01", "02", "03"]
    return root


@pytest.mark.parametrize("number,field", [("01", "build_name"), ("02", "publish_name"), ("03", "consume_name")])
def test_public_history_and_stage_logs_reproduce_incident(incidents, number, field, tmp_path):
    folder = incidents / number
    assert {p.name for p in folder.iterdir()} == {"project", "logs", "contract.json"}
    project = folder / "project"
    failed = Revision(project)
    good = Revision(project, failed.base)
    public = {"ci.json", "contract.json", "pipeline.py", "service.properties"}
    assert set(good.entries) == set(failed.entries) == public
    assert {p.name for p in project.iterdir()} == public | {".git"}
    assert git(project, "log", "--all", "--format=%s").splitlines() == ["Prepare revision", "Reference revision"]
    assert failed.changes() == b"M\tci.json\n"
    original = json.loads(good.file("ci.json"))
    assert set(original.values()) == {"service-2.0.jar"}
    assert json.loads(failed.file("ci.json")) == {**original, field: "service-1.0.jar"}

    evidence = Evidence((folder / "logs").iterdir())
    stages = ("produce", "publish", "receive", "consume")
    assert set(evidence.logs) == {op + ".log" for op in stages}
    for op in stages:
        line, *messages = evidence.log(op + ".log").decode().splitlines()
        prefix, name, data = line.split(" ", 2)
        assert (prefix, name) == ("CI-TRANSFER", op)
        assert json.loads(data) == stage(op, project, tmp_path / "replay")
        assert messages == (["JAR not found"] if op == "consume" else [])
    assert not git(project, "status", "--porcelain")


@pytest.mark.parametrize("number", ["01", "02", "03"])
def test_external_check_runs_on_clean_snapshots(incidents, number, tmp_path):
    folder = incidents / number
    failed = Revision(folder / "project")
    contract = Contract(folder / "contract.json")
    assert {p for p in failed.entries if contract.permits(p)} == {"ci.json"}
    fields = read_json(folder / "contract.json")["fields"]
    assert fields == {"ci.json": [["build_name"], ["publish_name"], ["consume_name"]]}
    assert set(contract.protected) == set(failed.entries) - {"ci.json"}
    check, = contract.checks
    assert check["name"] == contract.target == "consume"
    assert check["failure"] == "JAR not found"
    assert check["artifact"]["members"] == ["META-INF/MANIFEST.MF", "service.properties"]

    # Execute only the known fixture command. These tests do not need a host sandbox backend.
    def run(snapshot):
        return subprocess.run(check["argv"], cwd=snapshot, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=10)

    failed.snapshot(tmp_path / "incident")
    incident = run(tmp_path / "incident")
    assert incident.returncode == 1 and incident.stdout.strip() == check["failure"]
    assert not (tmp_path / "incident/release.jar").exists()
    good = Revision(failed.root, failed.base)
    good.snapshot(tmp_path / "base")
    release = tmp_path / "base/release.jar"
    assert not release.exists()
    base = run(tmp_path / "base")
    assert base.returncode == 0 and base.stdout.strip() == check["success"]
    assert hashlib.sha256(release.read_bytes()).hexdigest() == check["artifact"]["sha256"]
    assert collect_evidence(tmp_path / "base", check)["A"]["state"] == "passed"
    release.unlink()
    # The consumer alone would accept a complete handoff of the wrong version.
    config = tmp_path / "base" / "ci.json"
    write_json(config, {k: "service-1.0.jar" for k in read_json(config)})
    wrong = run(tmp_path / "base")
    assert wrong.returncode != 0 and check["success"] not in wrong.stdout
    assert not release.exists()
    assert not git(failed.root, "status", "--porcelain")


def test_substitute_jar_fails_even_when_all_stages_agree_and_consumer_passes(incidents, tmp_path):
    folder = incidents / "01"
    check, = Contract(folder / "contract.json").checks
    good = Revision(folder / "project", "HEAD^")
    good.snapshot(tmp_path)
    # Simulate the same wrong payload passing intact through every stage of a separate build.
    (tmp_path / "service.properties").write_text("revision=substitute\n")
    result = subprocess.run(check["argv"], cwd=tmp_path, text=True, capture_output=True, timeout=10)
    assert result.returncode == 0 and result.stdout.strip() == check["success"]
    assert (tmp_path / "release.jar").is_file()
    assert collect_evidence(tmp_path, check)["A"]["state"] == "failed"
    assert not git(good.root, "status", "--porcelain")


def test_different_consumer_failure_is_not_an_incident(tmp_path, monkeypatch):
    original = open_transfer.prepare_transfer

    def invalid_name(slot, project):
        original(slot, project)
        path = project / "ci.json"
        write_json(path, {**read_json(path), "consume_name": ""})

    monkeypatch.setattr(open_transfer, "prepare_transfer", invalid_name)
    with pytest.raises(RuntimeError, match="did not reproduce"):
        open_transfer.prepare(tmp_path, "c")
