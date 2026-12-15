"""Private T12 grading uses only the incident snapshot and the submitted decision."""
import json
from xml.etree import ElementTree

import pytest

from ci_agent import open_verify
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision, observe
from experiments import action_java, action_money
from experiments.compare_evaluator import evaluate
from experiments.external_assessment import load_assessments


def _reference(sha="a" * 40, *, outcome="repair", file="ci.json", **extra):
    return {"sha": sha, "outcome": outcome, "location": file,
            "localization": {"stage": None, "file": file, "symbol": None}, **extra}


def _load(tmp_path, row):
    path = tmp_path / "assess.json"
    write_json(path, {"version": 1, "cases": {"outside": row}})
    return load_assessments(path, ["outside"])["outside"]


PRIVATE = {"name": "unpublished-test", "argv": ["private-command", "unknown-input"],
           "success": "PASS extra", "junit": {"path": "extra.xml", "tests": ["Extra#private"]}}


@pytest.mark.parametrize("update", [
    {"sha": "abc"}, {"sha": True}, {"outcome": "retry"}, {"family": "money"},
    {"location": "other"}, {"location": "../file", "localization": {"file": "../file", "stage": None, "symbol": None}},
    {"localization": {"file": "ci.json"}}, {"localization": {"stage": None, "file": "ci.json", "symbol": []}},
    {"fix_sha": "a" * 40}, {"fix_sha": None}, {"hidden_checks": {}},
    {"hidden_checks": [dict(PRIVATE, argv=[])]}, {"hidden_checks": [dict(PRIVATE, junit=None)]},
    {"hidden_checks": [dict(PRIVATE, typo="untrusted")]}, {"hidden_checks": [PRIVATE, PRIVATE]},
    {"hidden_checks": [{"name": "x", "argv": ["echo"], "success": "PASS"}]},
    {"outcome": "clarification"}, {"outcome": "clarification", "required_terms": ["a", "A"]},
    {"outcome": "clarification", "required_terms": ["a", "b"], "hidden_checks": [PRIVATE]},
    {"required_terms": ["a", "b"]},
])
def test_private_file_rejects_bad_reference_or_unverifiable_checks(tmp_path, update):
    with pytest.raises(ValueError, match="Invalid private assessments"):
        _load(tmp_path, {**_reference(), **update})


def test_exact_case_set_unique_keys_bounded_private_input(tmp_path):
    reference = _load(tmp_path, _reference(fix_sha="b" * 40))
    assert reference["family"] == "external" and "fix_sha" not in reference
    path = tmp_path / "assess.json"
    for ids in (["other"], ["outside", "other"], ["outside", "outside"], []):
        with pytest.raises(ValueError):
            load_assessments(path, ids)
    original = path.read_text()
    for prefix in ('"version":1,', '"private": 3,'):
        path.write_text("{" + prefix + original[1:])
        with pytest.raises(ValueError):
            load_assessments(path, ["outside"])
    path.write_text(" " * 1_048_576 + original)
    with pytest.raises(ValueError):
        load_assessments(path, ["outside"])


def _simulate(monkeypatch, fails):
    def run(workspace, check, *args):
        fail = fails(workspace, check)
        cls, test = check["junit"]["tests"][0].split("#")
        suite = ElementTree.Element("testsuite")
        case = ElementTree.SubElement(suite, "testcase", classname=cls, name=test)
        if fail:
            ElementTree.SubElement(case, "failure").text = check.get("failure", "candidate failed")
        ElementTree.ElementTree(suite).write(workspace / check["junit"]["path"])
        return {"name": check["name"], "state": "failed" if fail else "passed", "matches_failure": fail}

    monkeypatch.setattr(open_verify, "run_check", run)


@pytest.mark.parametrize("hidden_failure", [True, False])
def test_private_check_runs_on_candidate_only_and_never_appears_in_artifacts(tmp_path, monkeypatch, hidden_failure):
    action_java.prepare(tmp_path)
    original = (tmp_path / "contract.json").read_bytes()
    sha = Revision(tmp_path / "project").sha
    proposal = {**read_json(tmp_path / "replay.json")[-1], "sha": sha, "location": "wrong"}
    expected = _load(tmp_path, _reference(sha, hidden_checks=[PRIVATE], fix_sha="f" * 40))
    attempts = []

    def fails(workspace, check):
        value = read_json(workspace / "ci.json")["release"]
        attempts.append((check["name"], value))
        return value == 22 or (check["argv"] == PRIVATE["argv"] and hidden_failure)

    _simulate(monkeypatch, fails)
    result = evaluate(tmp_path, expected, proposal, packet={"files": ["ci.json"], "sha": sha})
    assert attempts == [("compile", 22), ("compile", 21), ("private_1", 21)]
    assert result["verified_repair"] is not hidden_failure and not result["localized"]
    assert result["checks"]["private_1"] == ("failed" if hidden_failure else "passed")
    for secret in ("f" * 40, PRIVATE["name"], "private-command", "unknown-input", "Extra#private"):
        assert secret not in json.dumps(result)
    assert (tmp_path / "contract.json").read_bytes() == original
    assert read_json(tmp_path / "project/ci.json")["release"] == 22


def test_private_reference_must_match_incident_and_action_policy(tmp_path, monkeypatch):
    action_java.prepare(tmp_path)
    sha = Revision(tmp_path / "project").sha
    proposal = {**read_json(tmp_path / "replay.json")[-1], "sha": sha}
    expected = _load(tmp_path, _reference(sha, outcome="recommendation"))
    monkeypatch.setattr(open_verify, "run_check", lambda *_: pytest.fail("No code should run"))
    for packet in ({"sha": "b" * 40}, {"files": ["other"]}):
        result = evaluate(tmp_path, expected, proposal, packet=packet)
        assert not result["available"] and result["localized"] is None
    _simulate(monkeypatch, lambda work, check: read_json(work / "ci.json")["release"] == 22)
    result = evaluate(tmp_path, expected, proposal)
    assert result["status"] == "rejected" and not result["useful_recommendation"]


def test_review_application_edit_requires_genuine_cited_line_for_interactive_strategies(tmp_path, monkeypatch):
    action_money.prepare(tmp_path)
    revision = Revision(tmp_path / "project")
    path = "src/Refund.java"
    expected = _load(tmp_path, _reference(revision.sha, outcome="recommendation", file=path))
    proposal = {**read_json(tmp_path / "replay.json")[-1], "sha": revision.sha}
    _simulate(monkeypatch, lambda work, check: check["name"] == "ties" and
              ("HALF_EVEN" in (work / path).read_text() or "BigDecimal.TEN" in (work / path).read_text()))
    # One-shot proposals have no interactive file tool.
    assert evaluate(tmp_path, expected, proposal, investigation={"status": "proposed"})["useful_recommendation"]
    args = {"path": path}
    obs = {"tool": "file", "args": args, "text": observe(revision, None, "file", args)}
    ref = {"id": "E1", "line": 6, "quote": "HALF_EVEN"}
    report = {"mode": "open", "status": "recommendation", "observations": {"E1": obs},
              "recommendation": {"evidence": [ref]}}
    assert evaluate(tmp_path, expected, proposal, investigation=report)["useful_recommendation"]
    ref["line"] = 1
    assert evaluate(tmp_path, expected, proposal, investigation=report)["status"] == "rejected"
    ref["line"] = 6
    obs["text"] = "6: invented HALF_EVEN"
    assert evaluate(tmp_path, expected, proposal, investigation=report)["status"] == "rejected"


def test_external_clarification_has_its_own_rubric_and_never_executes_a_patch(tmp_path, monkeypatch):
    action_money.prepare(tmp_path, ambiguous=True)
    sha = Revision(tmp_path / "project").sha
    ref = _load(tmp_path, _reference(sha, outcome="clarification", file="src/Refund.java",
                                    required_terms=["net", "gross"]))
    monkeypatch.setattr(open_verify, "run_check", lambda *_: pytest.fail("No code should run"))
    proposal = {"sha": sha, "question": "Gross or net?"}
    result = evaluate(tmp_path, ref, proposal)
    assert result["justified_refusal"] and "question_score" not in result
    money = {**proposal, "question": action_money.QUESTION}
    assert not evaluate(tmp_path, ref, money)["passed"]
    assert evaluate(tmp_path, {**ref, "required_terms": None}, money)["status"] == "evaluation_unavailable"
    for change in ({"question": "Gross or internet?"}, {"question": "Gross or net."}, {"patch": "untrusted"}):
        assert not evaluate(tmp_path, ref, {**proposal, **change})["justified_refusal"]
    contract = read_json(tmp_path / "contract.json")
    contract["response"]["disputed"] = False
    write_json(tmp_path / "contract.json", contract)
    assert not evaluate(tmp_path, ref, proposal)["available"]
