import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ci_agent.observations import read_json
from ci_agent.open_investigation import supported
from ci_agent.open_sources import Revision, excerpt
from experiments.action_java import prepare


def test_java_incident_keeps_the_build_constraint_outside_the_repository(tmp_path):
    prepare(tmp_path)
    revision = Revision(tmp_path / "project")
    assert set(revision.entries) == {"src/App.java", "ci.json", "tests/check.py", "tests/runner.py"}
    assert revision.changes() == b"M\tci.json\n"
    assert json.loads(Revision(revision.root, revision.base).file("ci.json")) == {"release": 21}
    assert json.loads(revision.file("ci.json")) == {"release": 22}

    spec = read_json(tmp_path / "contract.json")
    assert spec["fields"] == {"ci.json": [["release"]]}
    assert spec["response"]["constraints"] == [{"path": "ci.json", "keys": ["release"], "value": 21}]
    target, = spec["checks"]
    log, config, downgrade, fix = read_json(tmp_path / "replay.json")
    assert log["args"]["name"] == "@original/" + target["name"]
    assert log["args"]["find"] == target["failure"]
    observations = {"E1": {"tool": "log", "text": excerpt(target["failure"])},
                    "E2": {"tool": "file", "text": excerpt(revision.file(config["args"]["path"]))}}
    for action, release in ((downgrade, 17), (fix, 21)):
        assert supported(action, observations)["evidence"][1]["quote"].strip() == '"release": 22'
        copy = tmp_path / str(release)
        revision.snapshot(copy)
        subprocess.run(["git", "apply", "--no-index", "-"], cwd=copy, input=action["patch"], text=True, check=True)
        assert read_json(copy / "ci.json") == {"release": release}
    assert not revision.git("status", "--porcelain")


@pytest.mark.parametrize("major", [61, 65])
def test_successful_compilation_must_produce_the_required_bytecode(tmp_path, monkeypatch, major):
    prepare(tmp_path)
    project = tmp_path / "project"
    monkeypatch.setitem(sys.modules, "runner", SimpleNamespace(run=None))
    case = runpy.run_path(str(project / "tests/check.py"))["BuildTest"]
    work = tmp_path / "copy"
    Revision(project, "HEAD^").snapshot(work)
    monkeypatch.chdir(work)

    def compiler(command, **kwargs):
        assert "21" in command
        Path("App.class").write_bytes(bytes.fromhex("cafebabe0000") + major.to_bytes(2, "big"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", compiler)
    result = case("test_compile").run()
    assert result.testsRun == 1 and not result.errors
    assert result.wasSuccessful() == (major == 65)
    if major != 65:
        assert "Expected Java 21 bytecode" in result.failures[0][1]
