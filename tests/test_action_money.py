from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from experiments import action_money


def report(folder, status="recommendation"):
    revision = Revision(folder / "project")
    proposal = read_json(folder / "replay.json")[-1]
    result = {"status": status, "context": {"sha": revision.sha},
              "recommendation": {"patch": proposal.get("patch")}}
    (folder / "result").mkdir()
    write_json(folder / "result/investigation.json", result)
    return result


def test_money_contract_has_no_private_cases_and_ambiguous_replay_has_no_patch(tmp_path):
    clear, conflict = tmp_path / "clear", tmp_path / "conflict"
    action_money.prepare(clear)
    action_money.prepare(conflict, ambiguous=True)
    spec = read_json(clear / "contract.json")
    assert spec.pop("response") == {"requirement": action_money.REQUIREMENT, "application": ["src/*"]}
    disputed = read_json(conflict / "contract.json")
    assert disputed.pop("response") == {"requirement": action_money.DISPUTED, "disputed": True, "application": ["src/*"]}
    assert spec == disputed
    decision = read_json(clear / "replay.json")[-1]
    unclear = read_json(conflict / "replay.json")[-1]
    assert decision["kind"] == "propose" and decision["patch"]
    assert unclear["kind"] == "clarify" and unclear["question"] == action_money.QUESTION and "patch" not in unclear
    assert decision["evidence"] == unclear["evidence"]
    for folder in (clear, conflict):
        revision = Revision(folder / "project")
        public = b"".join(revision.file(path) for path in revision.entries)
        public += (folder / "replay.json").read_bytes() + (folder / "contract.json").read_bytes()
        assert all(item not in public for item in (b"extra_ties", b"extra_normal", b"12.345", b"3.1249"))


def test_evaluator_requires_completed_recommendation_for_same_revision(tmp_path):
    action_money.prepare(tmp_path)
    assert not action_money.evaluate(tmp_path)["passed"]
    data = report(tmp_path, "diagnosis_only")
    assert not action_money.evaluate(tmp_path)["passed"]
    data["status"] = "recommendation"
    data["context"]["sha"] = Revision(tmp_path / "project").base
    write_json(tmp_path / "result/investigation.json", data)
    assert "revision" in action_money.evaluate(tmp_path)["reason"]


@pytest.mark.parametrize("fails", [None, "extra_ties", "extra_normal"])
def test_evaluation_is_separate_and_includes_public_tests_and_controls(tmp_path, monkeypatch, fails):
    action_money.prepare(tmp_path)
    data = report(tmp_path)
    contract = read_json(tmp_path / "contract.json")
    original = tmp_path / "project/src/Refund.java"
    original.write_text("uncommitted edit\n")
    calls = []

    def simulate(workspace, check, timeout, image, frozen):
        assert not workspace.is_relative_to(tmp_path / "project")
        assert any(dest == Path("/work/tests") for _, dest in frozen)
        code = (workspace / "src/Refund.java").read_text()
        assert "HALF_UP" in code and not (workspace / "report.xml").exists()
        control = "BigDecimal.TEN" in code
        calls.append((check["name"], control))
        failed = control or check["name"] == fails
        suite = ET.Element("testsuite")
        cls, name = check["junit"]["tests"][0].split("#")
        case = ET.SubElement(suite, "testcase", classname=cls, name=name)
        if failed:
            ET.SubElement(case, "failure").text = check.get("failure", "other case failed")
        ET.ElementTree(suite).write(workspace / "report.xml")
        return {"name": check["name"], "state": "failed" if failed else "passed", "matches_failure": control}

    monkeypatch.setattr("ci_agent.open_verify.run_check", simulate)
    result = action_money.evaluate(tmp_path)
    assert result["passed"] == (fails is None)
    assert result["sha"] == data["context"]["sha"]
    assert list(result["checks"]) == ["ties", "normal", "extra_ties", "extra_normal"]
    if fails is None:
        assert ("ties", True) in calls
    else:
        assert result["checks"][fails] == "failed"
    assert original.read_text() == "uncommitted edit\n"
    assert read_json(tmp_path / "result/investigation.json") == data
    assert read_json(tmp_path / "contract.json") == contract
    assert not (tmp_path / "result/verified.patch").exists()
