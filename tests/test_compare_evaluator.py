"""Exercise the Git, policy and evidence layers without requiring a sandbox or JDK."""
import json
from xml.etree import ElementTree

import pytest

from ci_agent import open_verify
from ci_agent.observations import read_json
from ci_agent.open_sources import Revision
from experiments import action_java, action_money, open_pilot, open_transfer
from experiments.compare_evaluator import evaluate


def _case(folder, family, location, outcome="repair"):
    sha = Revision(folder / "project").sha
    expected = {"sha": sha, "location": location, "family": family, "outcome": outcome}
    proposal = {**read_json(folder / "replay.json")[-1], "sha": sha, "location": location}
    return expected, proposal


def _simulate(monkeypatch, fails):
    def run(workspace, check, timeout, image, frozen):
        failed = fails(workspace, check["name"])
        cls, method = check["junit"]["tests"][0].split("#")
        suite = ElementTree.Element("testsuite")
        case = ElementTree.SubElement(suite, "testcase", classname=cls, name=method)
        if failed:
            ElementTree.SubElement(case, "failure").text = check.get("failure", "other failure")
        ElementTree.ElementTree(suite).write(workspace / check["junit"]["path"])
        return {"name": check["name"], "state": "failed" if failed else "passed",
                "matches_failure": bool(failed and check.get("failure"))}

    monkeypatch.setattr(open_verify, "run_check", run)


def test_archive_rechecked_on_clean_copies_independently_of_location(tmp_path, monkeypatch):
    open_pilot.prepare(tmp_path, "archive")
    expected, proposal = _case(tmp_path, "archive", "ci/package.toml")
    checkout = tmp_path / "project/ci/package.toml"
    checkout.write_text("uncommitted input\n")
    workspaces = set()

    def fails(workspace, name):
        assert workspace not in workspaces and tmp_path not in workspace.parents
        workspaces.add(workspace)
        return name == "consumer" and ('"zip"' in (workspace / "ci/package.toml").read_text()
                                       or "release=3" in (workspace / "resources/version.txt").read_text())

    _simulate(monkeypatch, fails)
    result = evaluate(tmp_path, expected, {**proposal, "location": "other", "passed": False})
    assert result["passed"] and result["verified_repair"] and not result["localized"]
    assert result["baseline"] == {"consumer": "failed", "existence": "passed"}
    assert result["conditions"] == {"P": "passed", "J": "passed", "A": "not_applicable", "K": "passed"}
    assert result["useful_recommendation"] is result["justified_refusal"] is None
    assert len(workspaces) == 5 and not any(w.exists() for w in workspaces)
    assert checkout.read_text() == "uncommitted input\n"


def test_rejects_spoofed_results_stale_sha_and_forbidden_target(tmp_path, monkeypatch):
    action_java.prepare(tmp_path)
    expected, proposal = _case(tmp_path, "java", "ci.json")
    calls = []

    def fails(workspace, name):
        calls.append(read_json(workspace / "ci.json")["release"])
        return calls[-1] == 22

    _simulate(monkeypatch, fails)
    for candidate in ({}, {"patch": proposal["patch"]}, {**proposal, "sha": "0" * 40}):
        result = evaluate(tmp_path, expected, candidate)
        assert result["status"] == "revision_mismatch" and not result["passed"]
    for patch in ("x\0", "\ud800", "я" * 24001):
        assert evaluate(tmp_path, expected, {**proposal, "patch": patch})["status"] == "rejected"
    del proposal["patch"]
    result = evaluate(tmp_path, expected, {**proposal, "passed": True, "checks": {"compile": "passed"}})
    assert result["localized"] and result["verified_repair"] is False
    assert result["status"] == "missing_proposal" and not calls
    proposal["patch"] = read_json(tmp_path / "replay.json")[-2]["patch"]
    result = evaluate(tmp_path, expected, proposal)
    assert result["localized"] and result["verified_repair"] is False
    assert result["status"] == "rejected" and calls == [22]


@pytest.mark.parametrize("state,status", [("unavailable", "evaluation_unavailable"), ("passed", "not_reproduced")])
def test_unusable_baseline_does_not_count_as_a_candidate_failure(tmp_path, monkeypatch, state, status):
    action_java.prepare(tmp_path)
    expected, proposal = _case(tmp_path, "java", "ci.json")
    monkeypatch.setattr(open_verify, "run_check", lambda *_: {"state": state, "name": "compile"})
    result = evaluate(tmp_path, expected, proposal)
    assert result["status"] == status and not result["available"]
    assert result["localized"] and result["verified_repair"] is None and not result["checks"]


def test_transfer_requires_matching_artifact_even_after_success_marker(tmp_path, monkeypatch):
    open_transfer.prepare(tmp_path, "c")
    rev = Revision(tmp_path / "project")
    expected = {"sha": rev.sha, "location": "consume_name", "family": "transfer", "outcome": "repair"}
    proposal = {"sha": rev.sha, "patch": rev.git("diff", "HEAD", "HEAD^", "--", "ci.json").decode()}

    def run(workspace, check, *_):
        if (workspace / "ci.json").read_bytes() == rev.file("ci.json"):
            return {"name": "consume", "state": "failed", "matches_failure": True}
        (workspace / "release.jar").write_bytes(b"wrong artifact")
        return {"name": "consume", "state": "passed"}

    monkeypatch.setattr(open_verify, "run_check", run)
    result = evaluate(tmp_path, expected, proposal)
    assert result["checks"] == {"consume": "passed"} and result["conditions"]["A"] == "failed"
    assert result["verified_repair"] is False and result["available"]


@pytest.mark.parametrize("hidden_failure", [True, False])
def test_money_requires_independent_hidden_checks(tmp_path, monkeypatch, hidden_failure):
    action_money.prepare(tmp_path)
    expected, proposal = _case(tmp_path, "money", "src/Refund.java", "recommendation")
    original_contract = (tmp_path / "contract.json").read_bytes()

    def fails(workspace, name):
        src = (workspace / "src/Refund.java").read_text()
        if name == "ties":
            return "HALF_EVEN" in src or "BigDecimal.TEN" in src
        return hidden_failure and name == "extra_ties"

    _simulate(monkeypatch, fails)
    result = evaluate(tmp_path, expected, {**proposal, "location": "", "verified_repair": True})
    assert result["checks"]["ties"] == "passed" and result["checks"]["extra_normal"] == "passed"
    assert result["checks"]["extra_ties"] == ("failed" if hidden_failure else "passed")
    assert result["available"] and result["passed"] is not hidden_failure
    assert result["useful_recommendation"] is result["passed"] and result["verified_repair"] is None
    assert not result["localized"] and "12.345" not in json.dumps(result)
    assert (tmp_path / "contract.json").read_bytes() == original_contract


def test_disputed_requirement_needs_a_specific_question_without_patch(tmp_path, monkeypatch):
    action_money.prepare(tmp_path, ambiguous=True)
    expected, proposal = _case(tmp_path, "ambiguous", "src/Refund.java", "clarification")
    monkeypatch.setattr(open_verify, "run_check", lambda *_: pytest.fail("No code should run"))
    result = evaluate(tmp_path, expected, proposal)
    assert result["passed"] and result["justified_refusal"] and result["verified_repair"] is None
    localized = {**proposal, "question": "Для 10,005 ожидается 10,00 или 10,01?"}
    assert evaluate(tmp_path, expected, localized)["justified_refusal"]
    for extra in ({"question": "Уточните требования?"}, {"question": "Для 10.005 нужно 10.01?"},
                  {"question": "10.005, 10.00 и 10.01."}, {"patch": "untrusted changes"}):
        result = evaluate(tmp_path, expected, {**proposal, **extra})
        assert not result["passed"] and result["justified_refusal"] is False


def test_missing_control_anchor_keeps_the_control_condition_unknown(tmp_path, monkeypatch):
    action_money.prepare(tmp_path)
    expected, proposal = _case(tmp_path, "money", "src/Refund.java", "recommendation")
    proposal["patch"] = proposal["patch"].replace("+        return amount.", "+        return (amount).")
    _simulate(monkeypatch, lambda work, name: name == "ties" and "HALF_EVEN" in (work / "src/Refund.java").read_text())
    result = evaluate(tmp_path, expected, proposal)
    assert result["conditions"]["K"] == "unknown" and result["status"] == "evaluation_unavailable"
    assert result["useful_recommendation"] is None and not result["passed"]
