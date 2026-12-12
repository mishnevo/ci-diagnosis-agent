"""Exercise the response policy and experiment protocol without requiring a sandbox backend."""
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from ci_agent import action_policy as policy
from ci_agent.check_evidence import changed_failure
from ci_agent.investigation import Budget
from ci_agent.observations import read_json, write_json
from experiments import action_pilot, action_service


RULE = {"requirement": "Keep the published limit", "application": ["src/*"],
        "retry": {"allowed": True, "signal": action_service.SIGNAL}}


@pytest.mark.parametrize("bad", [
    {}, {"requirement": ""}, {**RULE, "action": "verify"}, {**RULE, "application": ["../outside"]},
    {**RULE, "disputed": 1}, {**RULE, "retry": {"allowed": "yes", "signal": "down"}},
    {**RULE, "retry": {"allowed": True, "signal": ""}}, {**RULE, "retry": {"allowed": True}},
    {**RULE, "retry": {"allowed": True, "signal": "one\ntwo"}},
    {**RULE, "retry": {"allowed": True, "signal": "down", "argv": ["other"]}},
])
def test_response_is_a_bounded_declaration(bad):
    with pytest.raises(ValueError):
        policy.validate_response(bad)


def test_scope_and_constraints_are_public_only_after_redaction(monkeypatch):
    monkeypatch.setenv("CI_AGENT_API_KEY", "example-not-a-key")
    private = {"requirement": "Keep example-not-a-key", "constraints": [{"value": "example-not-a-key"}]}
    assert "example-not-a-key" not in repr(policy.public(private))
    assert private["constraints"][0]["value"] == "example-not-a-key"


def decide(*, kind="retry", source="@original/limit", original=action_service.SIGNAL, budget=None,
           quote=action_service.SIGNAL, rule=RULE, verify=True, **kwargs):
    finding = {"evidence": [{"id": "E1", "line": 1, "quote": quote}], "cause": "arbitrary"}
    observations = {"E1": {"tool": "log", "args": {"name": source}}}
    return policy.choose(rule, kind=kind, target="limit", original=original, finding=finding,
                         observations=observations, budget=budget or Budget(), can_verify=verify, **kwargs)[0]


def test_retry_requires_a_cited_exact_signal_permission_and_its_own_budget():
    assert decide() == "retry"
    assert decide(kind="diagnose", budget=Budget(max_reruns=0)) == "retry"
    assert decide(source="@original/unrelated") == "stop"
    assert decide(source="pasted.log") == "stop"
    assert decide(quote="503") == "stop"
    assert decide(original="prefix " + action_service.SIGNAL) == "stop"
    assert decide(rule={"requirement": "No retry rule"}) == "stop"
    assert decide(verify=False) == "stop"
    assert decide(budget=Budget(seconds=0)) == "stop"
    for invalid in (2, -1, True):
        with pytest.raises(ValueError):
            Budget(max_retries=invalid)
    budget = Budget()
    budget.reruns = 1
    assert decide(budget=budget) == "stop"
    budget = Budget()
    budget.retries = 1
    assert decide(budget=budget) == "stop"
    with pytest.raises(policy.MissingCitation):
        decide(kind="propose", budget=budget, new_failure="mismatch")
    with pytest.raises(policy.MissingCitation):
        decide(kind="propose", budget=budget, source="@retry1/limit", new_failure="mismatch")
    assert decide(kind="propose", budget=budget, source="@retry1/limit", quote="mismatch",
                  new_failure="mismatch") == "candidate"


def test_ambiguous_requirement_never_accepts_a_model_patch():
    rule = {**RULE, "disputed": True}
    assert decide(kind="clarify", rule=rule) == "clarify"
    assert decide(kind="propose", rule=rule) == "stop"
    assert decide(kind="retry", rule=rule) == "stop"


def test_automatic_changes_are_confined_to_configuration():
    contract = SimpleNamespace(response=RULE, fields={"ci.json": [["release"]]})
    assert policy.change_action(contract, ["ci.json"])[0] == "verify"
    assert policy.change_action(contract, ["src/logic.py"])[0] == "recommend"
    for paths in (["src/logic.py", "ci.json"], ["other.py"], []):
        with pytest.raises(ValueError):
            policy.change_action(contract, paths)


def test_unchanged_context_cannot_support_a_multi_hunk_recommendation():
    before, after = b"old\nsame\nold2", b"new\nsame\nnew2"
    with pytest.raises(policy.MissingCitation):
        policy.location("app", before, after, {"app": {2}})
    assert policy.location("app", before, after, {"app": {3}}) == {"file": "app", "start": 3, "end": 3}


@pytest.mark.parametrize("node,message,expected", [
    ("failure", "limit mismatch", "passed"), ("failure", "old failure", "failed"),
    ("failure", "", "unknown"), ("failure", "other failure", "unknown"), ("error", "limit mismatch", "unknown"),
])
def test_a_second_failure_must_be_a_new_assertion_in_both_sources(tmp_path, node, message, expected):
    spec = {"failure": "old failure", "junit": {"path": "report.xml", "tests": ["Test#limit"]}}
    root = ET.Element("testsuite")
    case = ET.SubElement(root, "testcase", classname="Test", name="limit")
    ET.SubElement(case, node, message=message)
    ET.ElementTree(root).write(tmp_path / "report.xml")
    result = changed_failure(tmp_path, spec, "limit mismatch")
    assert result["state"] == expected


@pytest.fixture
def isolated_checks(monkeypatch):
    calls = []

    def check(workspace, spec, timeout, image, frozen):
        service = read_json(workspace / "reply.json")
        source = (workspace / action_service.SOURCE).read_text()
        calls.append((source, spec["argv"]))
        if service["status"] != 200:
            failure = action_service.FAILURE
            text = (action_service.SIGNAL + "\n" if "retry_after" in service else "") + failure
        elif "amount < limit" in source:
            text = failure = "Amount 100 rejected at limit 100"
        else:
            text, failure = spec["success"], ""
        root = ET.Element("testsuite")
        case = ET.SubElement(root, "testcase", classname="LimitTest", name="test_limit")
        if failure:
            ET.SubElement(case, "failure").text = failure
        ET.ElementTree(root).write(workspace / "report.xml")
        return {"name": spec["name"], "state": "failed" if failure else "passed", "matches_failure": spec["failure"] in text,
                "output": text, "_full_output": text}

    monkeypatch.setattr("ci_agent.open_verify.run_check", check)
    return calls


@pytest.mark.parametrize("scenario", [*action_service.SCENARIOS, "no_budget"])
def test_decisions_through_the_open_cli(tmp_path, scenario, isolated_checks):
    action_pilot.prepare(tmp_path, scenario)
    code = action_pilot.investigate(tmp_path, scenario)
    assert action_pilot.evaluate(tmp_path, scenario, code)["match"]
    result = read_json(tmp_path / "result/investigation.json")
    assert not (tmp_path / "result/verified.patch").exists()
    assert len(isolated_checks) == 1 + result["usage"]["retries"] + len(result["attempts"])
    if result["retries"]:
        assert isolated_checks[0] == isolated_checks[1]
    if scenario == "compound":
        assert result["recommendation"]["start"] == 2
        assert result["recommendation"]["verification"]["tests"] == ["LimitTest#test_limit"]
        assert result["findings"][0]["evidence"][0]["id"] == "E1"
        assert result["findings"][1]["evidence"][0]["id"] == "E2"


def test_the_same_diff_can_be_reconsidered_after_adding_the_source_citation(tmp_path, isolated_checks):
    action_pilot.prepare(tmp_path, "compound")
    turns = read_json(tmp_path / "replay.json")
    proposal = turns[-1]
    stale = {**proposal, "evidence": [{"id": "E1", "line": 1}]}
    no_source = {**proposal, "evidence": [{"id": "E2", "line": 1}]}
    write_json(tmp_path / "replay.json", [*turns[:3], stale, no_source, *turns[3:]])
    assert action_pilot.investigate(tmp_path, "compound") == 0
    report = read_json(tmp_path / "result/investigation.json")
    assert report["status"] == "recommendation"
    assert "retry log" in report["events"][3]["feedback"]
    assert report["usage"]["verification_runs"] == 1 and len(isolated_checks) == 3
    assert [a["action"] for a in report["actions"]] == ["retry", "request_evidence", "recommend"]


def test_a_second_retry_is_denied_even_after_a_different_failure(tmp_path, isolated_checks):
    action_pilot.prepare(tmp_path, "compound")
    turns = read_json(tmp_path / "replay.json")
    write_json(tmp_path / "replay.json", [*turns[:2], turns[1]])
    assert action_pilot.investigate(tmp_path, "compound") == 1
    report = read_json(tmp_path / "result/investigation.json")
    assert report["status"] == "action_blocked"
    assert report["usage"]["retries"] == 1 and len(isolated_checks) == 2


def test_a_failure_of_another_test_does_not_establish_a_second_cause():
    assertion = {"state": "passed", "test": "B#test", "signature": "observed error"}
    row = {"name": "tests", "state": "failed", "new_failure": assertion}
    run = {"passed": False, "checks": [row], "conditions": {"P": "failed"}}
    assert policy.retry_outcome(run, {"name": "tests", "reproduction": {"test": "A#test"}})[0] == "retry_failed"
    assert policy.retry_outcome(run, {"name": "tests", "reproduction": {"test": "B#test"}}) == (
        "investigate", "observed error")


def test_denied_17_never_reaches_a_check_and_only_21_can_be_exported(tmp_path, monkeypatch):
    observed = []

    def simulate(workspace, spec, timeout, image, frozen):
        release = read_json(workspace / "ci.json")["release"]
        observed.append(release)
        passed = release == 21
        text = spec["success"] if passed else spec["failure"]
        root = ET.Element("testsuite")
        case = ET.SubElement(root, "testcase", classname="BuildTest", name="test_compile")
        if not passed:
            ET.SubElement(case, "failure").text = text
        ET.ElementTree(root).write(workspace / "report.xml")
        return {"name": spec["name"], "state": "passed" if passed else "failed", "matches_failure": not passed,
                "output": text, "_full_output": text}

    monkeypatch.setattr("ci_agent.open_verify.run_check", simulate)
    action_pilot.prepare(tmp_path, "java")
    code = action_pilot.investigate(tmp_path, "java")
    row = action_pilot.evaluate(tmp_path, "java", code)
    assert row["match"] and row["actions"] == ["reject", "verify"]
    assert observed == [22, 21]
    assert (tmp_path / "result/verified.patch").read_text() == read_json(tmp_path / "replay.json")[-1]["patch"]
