"""Contract decisions at the CLI boundary, independent of the host sandbox backend."""
import json
import sys
import xml.etree.ElementTree as ET

import pytest

from ci_agent.__main__ import main
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from ci_agent.open_verify import Contract, Verifier
from experiments.open_pilot import git, prepare


@pytest.fixture
def incident(tmp_path):
    prepare(tmp_path, "archive")
    return read_json(tmp_path / "contract.json")


def run_cli(tmp_path, spec, monkeypatch, *, original="failure", candidate="passed", control="failure"):
    project = tmp_path / "project"
    calls = []

    def simulate(workspace, check, timeout, image, frozen):
        target = check["name"] == "consumer"
        broken = '"zip"' in (workspace / "ci/package.toml").read_text()
        mutated = "release=3" in (workspace / "resources/version.txt").read_text()
        state = "passed"
        if target:
            state = original if broken else control if mutated else candidate
        assert not (workspace / "report.xml").exists()
        calls.append((check["name"], broken, mutated))
        if state == "unavailable":
            return {"name": check["name"], "state": state}
        failed = target and (broken or mutated and control != "passed")
        output = check["failure"] if failed else check["success"]
        if state != "missing":
            report = ET.Element("testsuite")
            test = ET.SubElement(report, "testcase", classname="ContractTest", name="test_" + check["name"])
            if state == "mismatch":
                ET.SubElement(test, "failure", message="different error")
            elif state != "passed":
                ET.SubElement(test, state).text = output
            ET.ElementTree(report).write(workspace / "report.xml")
        return {"name": check["name"], "state": "failed" if failed else "passed", "exit": int(failed),
                "output": output, "matches_failure": failed}

    write_json(tmp_path / "contract.json", spec)
    out = tmp_path / "out"
    monkeypatch.setattr("ci_agent.open_verify.run_check", simulate)
    monkeypatch.setattr(sys, "argv", ["ci_agent", "investigate-open", "--project", str(project), "--max-reruns", "1",
                                     "--contract", str(tmp_path / "contract.json"), "--out", str(out),
                                     "--replay", str(tmp_path / "replay.json")])
    code = main()
    result = read_json(out / "investigation.json")
    assert code == int(result["status"] != "diagnosis_only")
    assert not (out / "verified.patch").exists()
    assert not git(project, "status", "--porcelain")
    return result, calls


@pytest.mark.parametrize("original,status", [
    ("missing", "verification_unavailable"), ("skipped", "not_reproduced"),
    ("mismatch", "not_reproduced"), ("passed", "not_reproduced"),
])
def test_failure_text_in_console_does_not_replace_original_assertion(tmp_path, incident, monkeypatch, original, status):
    report, _ = run_cli(tmp_path, incident, monkeypatch, original=original)
    assert report["status"] == status
    assert not report["attempts"] and report["usage"]["model_calls"] == 0


@pytest.mark.parametrize("candidate,control,condition,state", [
    ("skipped", "failure", "J", "failed"),
    ("missing", "failure", "J", "unknown"),
    ("unavailable", "failure", "P", "unknown"),
    ("passed", "passed", "K", "failed"),
    ("passed", "error", "K", "failed"),
    ("passed", "mismatch", "K", "failed"),
    ("passed", "missing", "K", "unknown"),
])
def test_an_unmet_condition_blocks_patch_export(tmp_path, incident, monkeypatch, candidate, control, condition, state):
    report, calls = run_cli(tmp_path, incident, monkeypatch, candidate=candidate, control=control)
    assert report["status"] == ("verification_failed" if state == "failed" else "verification_unavailable")
    outcome = report["attempts"][0]["verification"]
    assert outcome["conditions"][condition] == state and not outcome["passed"]
    assert outcome["fields"] == {"ci/package.toml": [["format"]]}
    assert sum(mutated for _, _, mutated in calls) == int(candidate == "passed")


def test_only_a_marker_cannot_certify_a_fix(tmp_path, incident, monkeypatch):
    del incident["checks"][1]["junit"]
    report, calls = run_cli(tmp_path, incident, monkeypatch)
    assert report["status"] == "diagnosis_only" and "marker" in report["reason"]
    assert report["context"]["objective"] == "diagnose" and not report["attempts"]
    assert len(calls) == 2


def test_a_preexisting_test_report_is_not_fresh_evidence(tmp_path, incident, monkeypatch):
    incident["checks"][0]["junit"]["path"] = "release.txt"
    report, calls = run_cli(tmp_path, incident, monkeypatch)
    assert report["status"] == "verification_unavailable"
    assert not calls and not report["events"]


def test_control_anchor_must_be_unique(tmp_path, incident, monkeypatch):
    incident["checks"][0]["control"]["find"] = "e"
    report, calls = run_cli(tmp_path, incident, monkeypatch)
    assert report["status"] == "verification_unavailable"
    assert report["attempts"][0]["verification"]["conditions"]["K"] == "unknown"
    assert not any(mutated for _, _, mutated in calls)


def test_no_implicit_whole_file_permission_for_a_configuration(tmp_path, incident, monkeypatch):
    del incident["fields"]
    report, calls = run_cli(tmp_path, incident, monkeypatch)
    assert report["status"] == "diagnosis_only" and "field selectors" in report["reason"]
    assert report["attempts"][0]["rejected"] and len(calls) == 2


def test_scope_includes_actual_control_files(tmp_path, incident):
    incident["protected"].append("config/no-such-rule.xml")
    write_json(tmp_path / "contract.json", incident)
    with pytest.raises(ValueError, match="missing"):
        Verifier(Revision(tmp_path / "project"), Contract(tmp_path / "contract.json"), tmp_path / "base")


@pytest.mark.parametrize("kind", ["duplicate", "typo", "no_failure", "other_test", "protected", "same_edit"])
def test_invalid_contract_cannot_silently_drop_a_requirement(tmp_path, incident, kind):
    spec = incident["checks"][0]
    control = spec["control"]
    if kind == "typo":
        spec["junti"] = spec.pop("junit")
    elif kind == "no_failure":
        del spec["failure"]
    elif kind == "other_test":
        control["test"] = "ContractTest#test_existence"
    elif kind == "protected":
        control["path"] = "tests/check.py"
    elif kind == "same_edit":
        control["replace"] = control["find"]
    text = json.dumps(incident)
    if kind == "duplicate":
        text = '{"checks": [],' + text[1:]
    path = tmp_path / "contract.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        Contract(path)
