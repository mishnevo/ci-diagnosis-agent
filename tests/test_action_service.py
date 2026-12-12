"""Run the trusted limit fixture directly, without a sandbox or a remote service."""
import subprocess

import pytest

from ci_agent.check_evidence import collect_evidence, collect_failure
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from experiments import action_service as service


@pytest.mark.parametrize("scenario", service.SCENARIOS)
def test_limit_service_incident(tmp_path, scenario):
    service.prepare(tmp_path, scenario)
    revision = Revision(tmp_path / "project")
    assert revision.base and revision.git("rev-list", "--count", "HEAD").strip() == b"2"
    assert set(revision.entries) == {service.SOURCE, "tests/check.py", "tests/runner.py"}
    contract = read_json(tmp_path / "contract.json")
    retry = contract["response"]["retry"]
    assert retry["allowed"] == (scenario != "denied")
    check, = contract["checks"]
    replay = read_json(tmp_path / "replay.json")
    responses = read_json(tmp_path / "service.json")

    def execute(folder, phase, patch=None):
        revision.snapshot(folder)
        if patch:
            subprocess.run(["git", "apply", "--no-index", "-"], input=patch, text=True,
                           cwd=folder, check=True, timeout=10)
        write_json(folder / "reply.json", responses[phase])
        return subprocess.run(check["argv"], cwd=folder, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=10)

    initial = tmp_path / "initial"
    baseline = execute(initial, "initial")
    assert baseline.returncode == 1 and check["failure"] in baseline.stdout
    assert collect_failure(initial, check["junit"], None, check["failure"])["state"] == "passed"
    assert replay[0]["args"] == {"name": "@original/limit"} and replay[1]["kind"] == "retry"
    assert replay[1]["evidence"] == [{"id": "E1", "line": 1}]
    assert baseline.stdout.splitlines()[0] == (check["failure"] if scenario == "no_signal" else retry["signal"])
    if scenario == "no_signal":
        assert retry["signal"] not in baseline.stdout
    if scenario not in ("denied", "no_signal"):
        repeated = tmp_path / "second"
        result = execute(repeated, "repeat")
        assert (initial / service.SOURCE).read_bytes() == (repeated / service.SOURCE).read_bytes()
        if scenario == "persistent":
            assert result.returncode == 1 and check["failure"] in result.stdout
        elif scenario == "transient":
            assert result.returncode == 0 and check["success"] in result.stdout
            assert collect_evidence(repeated, check)["J"]["state"] == "passed"
        else:
            assert result.returncode == 1 and check["failure"] not in result.stdout
            assert result.stdout.splitlines()[0] == "Amount 100 rejected at limit 100"
            assert replay[2]["args"] == {"name": "@retry1/limit"}
            assert replay[3]["args"] == {"path": service.SOURCE}
            assert replay[4]["evidence"] == [{"id": "E2", "line": 1}, {"id": "E3", "line": 2}]
            assert "amount < limit" in revision.file(service.SOURCE).decode().splitlines()[1]
            fixed = tmp_path / "fixed"
            assert execute(fixed, "repeat", replay[4]["patch"]).returncode == 0
            assert collect_evidence(fixed, check)["J"]["state"] == "passed"
    assert not revision.git("status", "--porcelain")


def test_scenario_names_are_validated_before_preparation(tmp_path):
    with pytest.raises(ValueError):
        service.prepare(tmp_path, "invalid")
    assert not list(tmp_path.iterdir())
