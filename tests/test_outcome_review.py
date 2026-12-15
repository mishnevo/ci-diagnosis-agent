"""Synthetic incidents: separate measured test outcomes from supported explanations."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from ci_agent.adviser import Adviser, InvalidCompletion
from ci_agent.incident_graph import IncidentGraph
from ci_agent.investigation import Budget
from ci_agent.open_investigation import investigate
from ci_agent.open_sources import Evidence
from experiments.check_trace import check
from experiments.compare import _proposal

FILE = "app/period.py"
CHECK = "snapshot"
TEST = "PeriodTest#test_week"
KEY = f"passed:{CHECK}:{TEST}"
REASON = "An older application was deployed"
REQUIREMENT = "The specification uses Sunday; the test expects Monday."
ACTION = {"kind": "clarify", "question": "Should the week start on Sunday or Monday?",
          "cause": "The test and specification choose different first days.",
          "location": FILE, "evidence": [{"id": "E1", "line": 1}]}
INSPECT = {"kind": "inspect", "tool": "file", "args": {"path": FILE},
           "hypothesis": "Compare the configured day with the test", "expect": "A choice of day"}
DIAGNOSE = {"kind": "diagnose", "cause": "The code sets the first day to Sunday instead of Monday",
            "location": FILE, "evidence": [{"id": "E1", "line": 1}, {"id": "E2", "line": 1}]}
STOP = {"kind": "stop", "reason": "Need additional records"}


def plan(*locations, predicted="no"):
    return {"kind": "plan", "version": 2, "probes": [{"id": "x", "key": KEY}],
            "hypotheses": [dict(id="v" + str(i), location=loc, cause=REASON if not i else "Date logic changed",
                                predictions={"x": [predicted]}, required=["x"])
                           for i, loc in enumerate(locations)]}


class Replies:
    model = "test-only"

    def __init__(self, turns):
        self.requests = []
        self.turns = iter(turns)

    def complete(self, messages, maximum, timeout):
        self.requests.append(json.loads(messages[-1]["content"]))
        value = next(self.turns)
        if isinstance(value, Exception):
            raise value
        return value, 31


class Checks:
    def __init__(self, disputed, reproduced, retry, test):
        self.calls = []
        self.reproduced = reproduced
        self.test = test
        self.contract = SimpleNamespace(target=CHECK, editable=[FILE], protected=["tests/*"],
                                        response={"requirement": REQUIREMENT if disputed else "Use Monday",
                                                  "disputed": disputed})
        if retry:
            self.contract.response["retry"] = {"allowed": True, "signal": "expected Monday, observed Sunday"}

    def retry(self, budget):
        assert budget.retries == 1
        return {"passed": True, "checks": [{"name": CHECK, "state": "passed"}]}

    def run(self, patch, budget, **kwargs):
        self.calls.append(patch)
        assert patch is None, "This test must not execute a candidate"
        return {"checks": [{"name": CHECK, "state": "failed", "matches_failure": self.reproduced,
                            "reproduction": {"test": self.test, "state": "passed"},
                            "_full_output": "expected Monday, observed Sunday"}]}


@pytest.fixture
def run(tmp_path):
    def run(*turns, disputed=False, policy="adaptive", report="failure", verify=True,
            reproduced=True, text=b'first_day = "Sunday"', retry=False, test=TEST,
            attachment=CHECK + ".xml", sibling=None, ablation=None, **limits):
        path = tmp_path / attachment
        outcomes = {"failure": "<failure/>", "skipped": "<skipped/>", "passed": ""}
        tests = {TEST: report}
        if sibling:
            tests["PeriodTest#test_normal"] = sibling
        cases = "".join(f'<testcase classname="PeriodTest" name="{name.split("#")[1]}">'
                        f'{outcomes[state]}</testcase>' for name, state in tests.items())
        xml = f"<testsuite>{cases}</testsuite>".encode()
        path.write_bytes(xml)
        evidence = Evidence([path])
        revision = SimpleNamespace(sha="a" * 40, base=None, file=lambda name: text)
        spec = {"version": 1, "scope": dict(repository="local/days", sha=revision.sha, run=1, attempt=1),
                "sources": {CHECK: dict(kind="junit", name=path.name, sha256=hashlib.sha256(xml).hexdigest(),
                                        tests=list(tests))}, "order": [], "transfers": []}
        graph = IncidentGraph(spec, revision, evidence)
        start = dict(sha=revision.sha, operations=graph.operations, locations=[CHECK, FILE, "other.py"],
                     files=[FILE, "other.py"], stages=[])
        service, checks = Replies(turns), Checks(disputed, reproduced, retry, test)
        budget = Budget(**({"max_tokens": 64000, "max_model_calls": len(turns) or 1} | limits))
        result = investigate(revision, evidence, Adviser(service), budget, checks if verify else None,
                             symptom="Wrong week boundary", policy=policy, graph=graph, comparison=start, ablation=ablation)
        assert checks.calls == ([None] if verify else [])
        if policy != "model":
            assert check(result) == len(result["trace"])
        return result, service.requests
    return run


def test_matched_profile_does_not_force_an_overwritten_cause_or_location(run):
    result, calls = run(plan(CHECK), INSPECT, DIAGNOSE)
    assert "confirmed" not in calls[1]["incident"] and REASON not in repr(calls[1])
    assert result["matched_hypotheses"][0]["cause"] == REASON
    assert result["status"] == "diagnosis_only"
    finding = result["diagnosis"]
    assert finding["cause"] == DIAGNOSE["cause"] and finding["location"] == FILE
    assert finding["basis"] == "test_and_source" and not finding["cause_verified"]
    assert [e["id"] for e in finding["evidence"]] == ["E1", "E2"]
    assert result["usage"]["probes"] == 2 and result["usage"]["charged_tokens"] == 93


@pytest.mark.parametrize("change", [
    {"location": CHECK}, {"location": "other.py"}, {"location": None},
    {"evidence": [{"id": "E2", "line": 1}]}, {"evidence": [{"id": "E1", "line": 1}]},
    {"evidence": [{"id": "E1", "line": 1}, {"id": "E2", "quote": "first_day"}]},
])
def test_cannot_claim_the_failure_site_or_an_uncited_file(run, change):
    report, _ = run(plan(CHECK), INSPECT, DIAGNOSE | change, STOP)
    assert report["events"][2]["feedback"]
    assert report["status"] == "insufficient_evidence" and report["diagnosis"] is None


def test_redacted_source_line_cannot_become_independent_evidence(run):
    report, _ = run(plan(CHECK), INSPECT, DIAGNOSE, STOP, text=b'token=hidden_secret')
    assert report["diagnosis"] is None and "hidden_secret" not in repr(report)


def test_test_only_no_repair_context_cannot_prove_a_cause(run):
    result, calls = run(plan(CHECK), verify=False)
    assert result["status"] == "insufficient_evidence" and not result["diagnosis"]
    assert len(calls) == 1 and "confirmed" not in result["context"]


@pytest.mark.parametrize("policy", ["adaptive", "fixed", "reserve"])
def test_exhaustion_allows_only_a_final_question_on_a_disputed_contract(run, policy):
    report, requests = run(plan(CHECK, FILE), ACTION, STOP, disputed=True, policy=policy)
    assert len(requests) == 2 and requests[1]["incident"]["matched_evidence"]["clarification_only"]
    assert [e["phase"] for e in report["events"]] == ["plan", "open"]
    assert report["planner_stop"] == "catalogue_exhausted"
    assert report["status"] == "needs_clarification" and report["question"] == ACTION["question"]
    assert report["diagnosis"] is None and report["usage"]["probes"] == 1
    assert not report["attempts"] and report["usage"]["verification_runs"] == 0
    proposal = _proposal(report, "a" * 40)
    assert proposal["location"] == FILE and proposal["cause"] == ACTION["cause"]
    assert proposal["question"] == ACTION["question"] and "patch" not in proposal


@pytest.mark.parametrize("reply", [
    INSPECT, DIAGNOSE, plan(CHECK), {"kind": "retry"}, ACTION | {"patch": "unauthorized"},
    ACTION | {"question": "!"}, ACTION | {"location": "guessed"},
    ACTION | {"evidence": [{"id": "unknown", "line": 1}]}, InvalidCompletion(31),
])
def test_terminal_conflict_review_has_no_side_effects_or_retries(run, reply):
    report, requests = run(plan(CHECK, FILE), reply, ACTION, disputed=True)
    assert len(requests) == 2 and report["status"] == "invalid_response"
    assert report["usage"]["charged_tokens"] == 62 and report["usage"]["probes"] == 1
    assert not report["actions"] and not report["attempts"] and not report["diagnosis"]
    assert "question" not in _proposal(report, "a" * 40)


def test_exhaustion_is_not_permission_to_replan_or_reread_tests(run):
    result, calls = run(plan(CHECK, FILE), INSPECT | {"tool": "fact", "args": {"key": KEY}}, INSPECT, DIAGNOSE)
    assert [event["phase"] for event in result["events"]] == ["plan", "open", "open", "open"]
    assert result["events"][1]["feedback"] and result["usage"]["probes"] == 2
    assert result["status"] == "diagnosis_only" and result["diagnosis"]["location"] == FILE
    assert not calls[1]["incident"]["matched_evidence"]["clarification_only"]


def test_source_review_is_explicitly_bounded(run):
    result, calls = run(plan(CHECK, FILE), INSPECT, INSPECT | {"args": {"path": "other.py"}},
                        INSPECT | {"args": {"path": FILE, "start": 2}}, DIAGNOSE)
    assert len(calls) == 4 and result["status"] == "insufficient_evidence"
    assert result["usage"]["probes"] == 3 and not result["diagnosis"]


@pytest.mark.parametrize("settings,expected", [
    ({"max_probes": 1}, "budget_exhausted"), ({"max_model_calls": 1}, "budget_exhausted"),
    ({"report": "skipped"}, "insufficient_evidence"), ({"report": "passed"}, "insufficient_evidence"),
])
def test_no_fallback_without_known_failure_or_remaining_budget(run, settings, expected):
    result, calls = run(plan(CHECK, FILE), ACTION, disputed=True, **settings)
    assert result["status"] == expected and len(calls) == 1 and not result["diagnosis"]


def test_neither_refuted_plan_nor_unreproduced_case_can_launch_repair(run):
    result, calls = run(plan(CHECK, predicted="yes"), INSPECT)
    assert len(calls) == 1 and result["status"] == "insufficient_evidence"
    result, calls = run(plan(CHECK, FILE), ACTION, disputed=True, reproduced=False)
    assert not calls and result["status"] == "not_reproduced"


def test_model_stop_and_transport_error_do_not_trigger_a_new_turn(run):
    for turn, expected in [(dict(STOP, version=2), "insufficient_evidence"), (TimeoutError(), "provider_error")]:
        result, calls = run(turn, ACTION, disputed=True)
        assert result["status"] == expected and len(calls) == 1
        assert "planner_stop" not in result and "clarification" not in result


@pytest.mark.parametrize("settings", [{"test": None}, {"test": "PeriodTest#test_other"},
                                      {"attachment": "other.xml"}])
def test_fallback_requires_same_bound_report_and_reproduced_test(run, settings):
    report, calls = run(plan(CHECK, FILE), ACTION, disputed=True, **settings)
    assert report["status"] == "insufficient_evidence" and len(calls) == 1


def test_external_source_alias_does_not_change_the_target_binding():
    from ci_agent.outcome_review import exhausted_basis
    op = {"op": "passed", "source": "junit_snapshot", "item": TEST}
    graph = SimpleNamespace(operations={"k": op}, sources={"junit_snapshot": dict(kind="junit", name="snapshot.xml")})
    result = dict(planner_stop="catalogue_exhausted", references={"k": "E1"},
                  observations={"E1": dict(complete=True, fact={"value": "no"}, text="1: failed")})
    target = dict(name=CHECK, reproduction=dict(test=TEST, state="passed"))
    assert exhausted_basis(result, graph, target, True) == [{"id": "E1", "line": 1, "quote": "failed"}]
    assert not exhausted_basis(result, graph, {"name": CHECK}, True)


def test_no_stale_cause_or_unexecuted_candidate_after_a_question(run):
    report, _ = run(plan(CHECK), INSPECT, DIAGNOSE | {"kind": "propose"}, ACTION, disputed=True)
    assert report["status"] == "needs_clarification" and report["diagnosis"] is None
    assert [a["action"] for a in report["actions"]] == ["clarify"] and not report["attempts"]


def test_retry_still_uses_explicit_log_policy_and_budget(run):
    original = dict(INSPECT, tool="log", args={"name": "@original/" + CHECK})
    other = dict(original, args={"name": "private.log"})
    request = dict(DIAGNOSE, kind="retry", location=CHECK)
    report, _ = run(plan(CHECK), other, original, request, retry=True)
    assert report["status"] == "retry_succeeded" and report["usage"]["retries"] == 1
    assert report["usage"]["probes"] == 2 and report["events"][1]["feedback"]
    report, _ = run(plan(CHECK), original, STOP, retry=True, max_retries=0)
    assert report["status"] == "insufficient_evidence" and not report["retries"]
    assert report["usage"]["probes"] == 1 and report["events"][1]["feedback"]


def test_review_classification_is_per_hypothesis_not_per_graph_or_prediction():
    from ci_agent.outcome_review import outcomes_only
    graph = SimpleNamespace(operations={"a": {"op": "passed"}, "b": {"op": "equals"}})
    version = SimpleNamespace(required=["a"], predictions={"a": ("no",), "b": ("yes",)})
    assert outcomes_only(version, graph)
    version.required.append("b")
    assert not outcomes_only(version, graph)


@pytest.mark.parametrize("sibling, expected", [("passed", "yes"), ("failure", "no")])
@pytest.mark.parametrize("turns, disputed", [([ACTION], True), ([INSPECT, DIAGNOSE], False)])
def test_a_sibling_cannot_authorise_review_even_in_the_same_xml(run, sibling, expected, turns, disputed):
    sibling_plan = plan(CHECK, predicted=expected)
    sibling_plan["probes"][0]["key"] = f"passed:{CHECK}:PeriodTest#test_normal"
    result, calls = run(sibling_plan, *turns, sibling=sibling, disputed=disputed)
    assert result["matched_hypotheses"] and len(result["trace"]) == 1
    assert result["status"] == "insufficient_evidence" and result["diagnosis"] is None
    assert len(calls) == 1 and not result["actions"] and "clarification" not in result


@pytest.mark.parametrize("settings", [{"test": None}, {"test": "PeriodTest#test_other"},
                                      {"attachment": "another.xml"}, {"report": "passed"}])
def test_matched_review_requires_same_failed_test_and_report(run, settings):
    version = plan(CHECK, predicted="yes" if settings.get("report") == "passed" else "no")
    result, calls = run(version, ACTION, disputed=True, **settings)
    assert result["matched_hypotheses"] and not result["diagnosis"]
    assert result["status"] == "insufficient_evidence" and len(calls) == 1


def test_a_discriminating_target_not_in_required_is_still_mandatory(run):
    # The target rules out v1, but v0 only declared the sibling as required.
    version = plan(CHECK, FILE)
    version["probes"].append({"id": "y", "key": f"passed:{CHECK}:PeriodTest#test_normal"})
    version["hypotheses"][0].update(predictions={"x": ["no"], "y": ["yes"]}, required=["y"])
    version["hypotheses"][1]["predictions"]["x"] = ["yes"]
    sibling_only = dict(ACTION, evidence=[{"id": "E2", "line": 1}])
    both = dict(ACTION, evidence=ACTION["evidence"] + sibling_only["evidence"])
    result, calls = run(version, sibling_only, both, sibling="passed", disputed=True)
    assert result["references"][KEY] == "E1" and result["usage"]["probes"] == 2
    assert [r["id"] for r in result["matched_hypotheses"][0]["evidence"]] == ["E2"]
    assert {e["id"] for e in calls[1]["incident"]["matched_evidence"]["evidence"]} == {"E1", "E2"}
    assert result["events"][1]["feedback"] and len(calls) == 3
    assert result["status"] == "needs_clarification" and not result["diagnosis"]


SIBLING = f"passed:{CHECK}:PeriodTest#test_normal"


def tied_plan():
    proposal = plan(CHECK, FILE)
    proposal["probes"].append({"id": "y", "key": SIBLING})
    for version in proposal["hypotheses"]:
        version["predictions"]["y"] = ["yes"]
    return proposal


@pytest.mark.parametrize("policy", ["adaptive", "fixed", "reserve"])
@pytest.mark.parametrize("disputed", [False, True])
def test_duplicate_plan_with_identical_optional_predictions_allows_review(run, policy, disputed):
    first = tied_plan()
    turns = [ACTION] if disputed else [INSPECT, DIAGNOSE]
    report, calls = run(first, first, *turns, disputed=disputed, policy=policy, sibling="passed")
    assert report["planner_stop"] == "indistinguishable_tests"
    assert [p["added"] for p in report["plans"]] == [["v0", "v1"], []]
    assert [s["probe"] for s in report["trace"]] == [KEY]
    assert report["references"] == {KEY: "E1"} and "confirmed" not in report["context"]
    assert [e["phase"] for e in report["events"]] == ["plan", "plan"] + ["open"] * len(turns)
    review = calls[2]["incident"]["matched_evidence"]
    assert review["clarification_only"] is disputed
    assert [e["id"] for e in review["evidence"]] == ["E1"]
    assert report["usage"]["probes"] == len(turns)
    if disputed:
        assert report["status"] == "needs_clarification" and report["diagnosis"] is None
        assert report["question"] == ACTION["question"] and not report["attempts"]
    else:
        assert report["status"] == "diagnosis_only" and not report["diagnosis"]["cause_verified"]
        assert [e["id"] for e in report["diagnosis"]["evidence"]] == ["E1", "E2"]


def test_a_productive_replan_still_gets_its_required_observation(run):
    new = plan("other.py")
    new["probes"][0]["key"] = SIBLING
    result, _ = run(tied_plan(), new, ACTION, sibling="passed", disputed=True)
    assert [s["probe"] for s in result["trace"]] == [KEY, SIBLING]
    assert result["planner_stop"] == "catalogue_exhausted"


def test_memory_ablation_can_reread_the_target_instead_of_using_the_duplicate(run):
    first = tied_plan()
    result, calls = run(first, first, dict(STOP, version=2), disputed=True, sibling="passed", ablation="memory")
    assert [s["probe"] for s in result["trace"]] == [KEY, KEY]
    assert len(calls) == 3 and result["status"] == "insufficient_evidence"
    assert "planner_stop" not in result and not result["actions"]


def test_identical_predictions_do_not_skip_a_required_control(run):
    first = tied_plan()
    for version in first["hypotheses"]:
        version["required"].append("y")
    result, _ = run(first, STOP, sibling="passed", disputed=True)
    assert {s["probe"] for s in result["trace"]} == {KEY, SIBLING}
    assert result["planner_stop"] == "catalogue_exhausted"


def test_an_omitted_prediction_is_not_agreement(run):
    first = tied_plan()
    del first["hypotheses"][1]["predictions"]["y"]
    result, calls = run(first, first, ACTION, sibling="passed", disputed=True)
    assert len(calls) == 2 and result["status"] == "insufficient_evidence"
    assert "planner_stop" not in result and not result["actions"]


@pytest.mark.parametrize("turns, expected", [
    ([dict(STOP, version=2)], "insufficient_evidence"),
    ([TimeoutError()], "provider_error"),
    ([{}, {}], "invalid_response"),
    ([plan("other.py")], "insufficient_evidence"),  # retrospective, not a duplicate
])
def test_an_unsuccessful_replan_cannot_enable_review(run, turns, expected):
    result, calls = run(tied_plan(), *turns, ACTION, disputed=True, sibling="passed")
    assert result["status"] == expected and len(calls) == 1 + len(turns)
    assert "planner_stop" not in result and not result["actions"]


@pytest.mark.parametrize("settings, expected, count", [
    ({"report": "skipped"}, "insufficient_evidence", 2),
    ({"test": "PeriodTest#test_normal"}, "insufficient_evidence", 2),
    ({"attachment": "another.xml"}, "insufficient_evidence", 2),
    ({"max_probes": 1}, "budget_exhausted", 1),
    ({"max_model_calls": 2}, "budget_exhausted", 2),
])
def test_indistinguishable_tests_still_need_a_failed_target_and_budget(run, settings, expected, count):
    first = tied_plan()
    result, calls = run(first, first, ACTION, disputed=True, sibling="passed", **settings)
    assert result["status"] == expected and len(calls) == count
    assert not result["actions"] and not result["diagnosis"]


def test_duplicate_plan_does_not_authorise_unverified_claims_or_extra_turns(run):
    first = tied_plan()
    result, calls = run(first, first, DIAGNOSE, STOP, sibling="passed")
    assert len(calls) == 4 and result["events"][2]["feedback"]
    assert not result["diagnosis"] and result["status"] == "insufficient_evidence"
    result, calls = run(first, first, INSPECT, ACTION, sibling="passed", disputed=True)
    assert len(calls) == 3 and result["status"] == "invalid_response"
    assert result["usage"]["probes"] == 1 and not result["actions"]


def test_replay_checks_unread_tests_and_the_final_plan(run):
    first = tied_plan()
    report, _ = run(first, first, ACTION, disputed=True, sibling="passed")
    with pytest.raises(ValueError, match="Unread operations"):
        check(dict(report, planner_stop="catalogue_exhausted"))
    with pytest.raises(ValueError, match="duplicate final plan"):
        check(dict(report, plans=report["plans"][:1]))
    for snapshot in report["plans"]:
        del snapshot["hypotheses"][1]["predictions"][SIBLING]
    with pytest.raises(ValueError, match="indistinguishable"):
        check(report)


def test_replay_needs_a_successful_replan_event_and_remaining_budget(run):
    first = tied_plan()
    report, _ = run(first, first, ACTION, disputed=True, sibling="passed")
    report["events"][1]["status"] = "provider_error"
    with pytest.raises(ValueError, match="replan event"):
        check(report)
    report["events"][1]["status"] = "received"
    report["plans"][-1]["event"] = 0
    with pytest.raises(ValueError, match="replan event"):
        check(report)
    report["plans"][-1]["event"] = 1
    step = report["trace"][-1]
    step["remaining_probes"] = 1
    step["remaining_after"]["probes"] = 0
    with pytest.raises(ValueError, match="budget"):
        check(report)


@pytest.mark.parametrize("extra", [{"patch": "unauthorized"}, {"tool": "file"}, {"retry": True}])
def test_model_cannot_hide_a_second_action_in_a_comparison_question(run, extra):
    result, _ = run(INSPECT, ACTION | extra, STOP, policy="model", disputed=True)
    assert result["status"] == "insufficient_evidence"
    assert result["events"][1]["feedback"] and not result["actions"]
    assert "question" not in _proposal(result, "a" * 40)


def test_model_can_resubmit_a_clean_question_after_rejection(run):
    result, _ = run(INSPECT, ACTION | {"patch": "not a question"}, ACTION, policy="model", disputed=True)
    assert result["status"] == "needs_clarification" and len(result["events"]) == 3
    assert len(result["actions"]) == 1 and not result["attempts"]
