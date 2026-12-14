import hashlib
import json
from types import SimpleNamespace

import pytest

from ci_agent.adviser import Adviser
from ci_agent.incident_graph import IncidentGraph
from ci_agent.investigation import Budget
from ci_agent.open_investigation import Replay, investigate
from ci_agent.open_sources import Evidence
from experiments.check_trace import check


ITEM = "app.jar"
PUBLISHED = f"contains:publish:{ITEM}"
RECEIVED = f"contains:receive:{ITEM}"


def version(key, location, **answers):
    return {"id": key, "cause": f"Mismatch at {location}", "location": location,
            "predictions": {k: [v] for k, v in answers.items()}, "required": list(answers)}


def plan(*versions):
    return {"kind": "plan", "version": 1, "hypotheses": list(versions),
            "probes": [{"id": name, "op": "contains", "source": name, "item": ITEM}
                       for name in ("receive", "publish", "consume")]}


@pytest.fixture
def incident(tmp_path):
    revision = SimpleNamespace(sha="a" * 40, base=None)
    scope = {"repository": "local/project", "run": 5, "attempt": 2, "sha": revision.sha}
    sources = {}
    for stage, items, seconds in [("publish", {ITEM: "b" * 64}, 1), ("receive", {}, 3), ("consume", {}, 4)]:
        path = tmp_path / (stage + ".log")
        path.write_text(f"CI-TRANSFER {stage} " + json.dumps({"inventory": items}))
        sources[stage] = {"kind": "log", "name": path.name, "stage": stage, "seconds": seconds,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    evidence = Evidence(tmp_path.glob("*.log"))
    spec = {"version": 1, "scope": scope, "sources": sources, "order": [["publish", "receive"]],
            "transfers": [["publish", "receive", ITEM], ["receive", "consume", ITEM]]}
    graph = IncidentGraph(spec, revision, evidence)

    def run(turns, *, verifier=None, policy="adaptive", **limits):
        transport = Replay(turns) if isinstance(turns, list) else turns
        budget = Budget(max_tokens=64000, max_model_calls=10, **limits)
        return investigate(revision, evidence, Adviser(transport), budget, verifier, "Missing package",
                           policy=policy, graph=graph)
    return run


def test_replan_after_delivery_gap_uses_all_prior_facts_and_preserves_old_ids(incident):
    class Service:
        model = "local"
        requests = []

        def complete(self, messages, max_output, timeout):
            request = json.loads(messages[-1]["content"])
            self.requests.append(request)
            if len(self.requests) == 1:
                return plan(version("h1", "publish", publish="no", receive="no"),
                            version("h2", "receive", publish="yes", receive="yes")), 88
            return plan(version("h1", "receive", publish="yes", receive="no", consume="no"),
                        version("h3", "publish", publish="no")), 112

    model = Service()
    result = incident(model)
    assert result["status"] == "diagnosis_only" and result["diagnosis"]["location"] == "receive"
    assert result["usage"]["charged_tokens"] == 200 and result["usage"]["probes"] == 3
    assert len(result["plans"]) == len(model.requests) == 2
    first, second = model.requests
    assert first["facts"] == {} and first["context"]["transfers"][0]["state"] == "declared"
    assert second["context"]["transfers"][0]["state"] == "missing_at_destination"
    assert second["facts"][PUBLISHED]["value"] == "yes" and second["facts"][RECEIVED]["value"] == "no"
    assert result["rejected"] == {"h1": [PUBLISHED], "h2": [RECEIVED], "h3": [PUBLISHED]}
    assert result["diagnosis"]["hypothesis"] != "h1"
    assert {row["id"] for row in result["diagnosis"]["evidence"]} == {"E1", "E2", "E3"}
    assert check(json.loads(json.dumps(result))) == 3


def test_a_replacement_cannot_be_confirmed_by_merely_repeating_seen_facts(incident):
    result = incident([plan(version("x", "publish", publish="no")),
                       plan(version("new", "consume", publish="yes"))])
    assert result["status"] == "insufficient_evidence" and not result["diagnosis"]
    assert result["plans"][1]["retrospective"][0]["key"] == "new"
    assert "new observation" in result["question"]


def test_evidence_is_local_even_when_both_policies_share_graph_instance(incident):
    first = incident([plan(version("h1", "receive", receive="no"))])
    second = incident([{"kind": "stop", "version": 1, "reason": "No data"}], policy="fixed")
    assert first["graph"]["transfers"][0]["state"] == "missing_at_destination"
    assert all(t["state"] == "declared" and not t["evidence"] for t in second["graph"]["transfers"])
    assert not second["observations"]


def test_unavailable_evidence_never_proves_absence(incident, tmp_path):
    (tmp_path / "receive.log").write_text("CI-TRANSFER receive " + json.dumps({"inventory": {}}) + "\n")
    result = incident([plan(version("x", "receive", receive="no")),
                       {"kind": "stop", "version": 1, "reason": "Need an independent inventory."}])
    assert result["status"] == "insufficient_evidence" and result["diagnosis"] is None
    assert result["open"] == ["x"] and not result["rejected"]
    obs = result["observations"]["E1"]
    assert obs["fact"]["value"] is None and not obs["complete"]
    assert "SHA-256" in obs["fact"]["detail"] and obs["scope"]["attempt"] == 2
    assert result["graph"]["transfers"][0]["state"] == "declared"
    assert RECEIVED in result["question"] and check(result) == 1


def test_repeated_rejected_plan_stops_without_another_read(incident):
    proposal = plan(version("p", "publish", publish="no"))
    result = incident([proposal, proposal, proposal])
    assert result["status"] == "insufficient_evidence" and not result["diagnosis"]
    assert result["usage"]["model_calls"] == 2 and result["usage"]["probes"] == 1
    assert not result["plans"][1]["added"] and check(result) == 1


def test_denied_source_leaves_cause_open(incident, monkeypatch):
    def denied(self, name):
        raise PermissionError("restricted")

    monkeypatch.setattr(Evidence, "log", denied)
    result = incident([plan(version("x", "publish", publish="no")),
                       {"kind": "stop", "version": 1, "reason": "Need another inventory"}])
    assert result["status"] == "insufficient_evidence" and not result["diagnosis"]
    assert result["open"] == ["x"] and not result["rejected"]
    assert result["observations"]["E1"]["fact"]["value"] is None
    assert check(result) == 1


def test_ambiguous_alternatives_are_not_independent_failures(incident):
    proposal = plan(version("h1", "publish", receive="no"), version("h2", "receive", receive="no"))
    result = incident([proposal, proposal])
    assert result["status"] == "insufficient_evidence" and result["open"] == ["h1", "h2"]
    assert not result["diagnosis"] and "question" in result


def test_two_independent_defects_are_recorded_separately(incident):
    # The two hypotheses depend on distinct observations.
    proposal = plan(version("x", "publish", publish="yes"), version("y", "receive", receive="no"))
    result = incident([proposal])
    assert result["status"] == "diagnosis_only" and result["compound"]
    assert [h["location"] for h in result["findings"]] == ["publish", "receive"]
    assert [h["evidence"][0]["id"] for h in result["findings"]] == ["E1", "E2"]
    assert not result["attempts"] and check(result) == 2


@pytest.fixture
def single_probe(tmp_path):
    revision = SimpleNamespace(sha="a" * 40, base=None)
    scope = {"repository": "local/project", "run": 5, "attempt": 2, "sha": revision.sha}
    path = tmp_path / "build.log"
    path.write_text('CI-TRANSFER build {"inventory":{}}')
    evidence = Evidence([path])
    source = {"kind": "log", "name": path.name, "stage": "build", "signals": ["inventory"],
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    spec = {"version": 1, "scope": scope, "sources": {"build": source}, "order": [], "transfers": []}
    graph = IncidentGraph(spec, revision, evidence)

    def run(*answers, policy="adaptive", ablation=None, **limits):
        plans = [{"kind": "plan", "version": 1,
                  "probes": [{"id": "q", **next(iter(graph.operations.values()))}],
                  "hypotheses": [version("x", "build", q=answer)]} for answer in answers]
        packet = {"sha": revision.sha, "locations": ["build"], "operations": graph.operations}
        return investigate(revision, evidence, Adviser(Replay(plans)), Budget(max_model_calls=5, **limits),
                           None, "Missing output", policy=policy, graph=graph,
                           comparison=packet if ablation else None, ablation=ablation)
    return run


@pytest.mark.parametrize("policy", ["adaptive", "fixed", "reserve"])
def test_exhausted_catalogue_never_sends_a_redundant_plan_request(single_probe, policy):
    report = single_probe("no", policy=policy)
    assert report["status"] == "insufficient_evidence" and not report["diagnosis"]
    assert "No unobserved operation" in report["reason"]
    assert report["usage"]["model_calls"] == 1 and check(report) == 1


def test_last_unknown_is_consumed_but_does_not_disprove_a_hypothesis(single_probe, tmp_path):
    (tmp_path / "build.log").write_text("different bytes")
    report = single_probe("no")
    assert report["status"] == "insufficient_evidence" and report["open"] == ["x"]
    assert not report["rejected"] and report["observations"]["E1"]["fact"]["value"] is None
    assert report["usage"]["model_calls"] == 1 and check(report) == 1


@pytest.mark.parametrize("answer,status", [("no", "budget_exhausted"), ("yes", "diagnosis_only")])
def test_last_probe_resolves_before_budget_and_catalogue_exhaustion(single_probe, answer, status):
    report = single_probe(answer, max_probes=1)
    assert report["status"] == status
    assert report["usage"]["model_calls"] == 1 and check(report) == 1


def test_memory_ablation_can_replan_and_read_the_same_probe(single_probe):
    report = single_probe("no", "yes", ablation="memory")
    assert report["status"] == "diagnosis_only"
    assert report["usage"]["model_calls"] == 2 and check(report) == 2
    assert report["trace"][0]["probe"] == report["trace"][1]["probe"]


def test_exhausted_plan_correction_is_a_measured_method_failure(incident):
    class InvalidPlan:
        model = "local"

        def complete(self, *args):
            proposal = plan(version("x", "publish", publish="yes"))
            proposal["probes"][0]["item"] = "unlisted-file"
            return proposal, 72

    report = incident(InvalidPlan())
    assert report["status"] == "invalid_response" and not report["plans"]
    assert [event["status"] for event in report["events"]] == ["invalid_response"] * 2
    assert report["usage"]["charged_tokens"] == 144 and report["usage"]["probes"] == 0


def test_provider_failure_and_probe_limit_have_different_statuses(incident):
    class Offline:
        model = "disconnected"

        def complete(self, *args):
            raise TimeoutError()

    assert incident(Offline())["status"] == "provider_error"
    proposal = plan(version("h", "receive", publish="yes", receive="no"))
    result = incident([proposal], max_probes=1)
    assert result["status"] == "budget_exhausted" and not result["diagnosis"]
    assert check(result) == 1
    result = incident([proposal], max_probes=0)
    assert result["status"] == "budget_exhausted" and result["usage"]["model_calls"] == 0


def test_repair_keeps_required_witnesses_and_reads_only_matching_check_logs(incident):
    class Checks:
        contract = SimpleNamespace(target="target", editable=["config.json"], protected=["tests/*"])
        calls = []

        def run(self, patch, budget):
            self.calls.append(patch)
            ok = patch == "revised\n"
            return {"passed": ok, "checks": [{"name": "target", "state": "passed" if ok else "failed",
                    "matches_failure": patch is None, "_full_output": "original" if patch is None else "candidate"}]}

    def inspect(name):
        return {"kind": "inspect", "tool": "log", "args": {"name": name + "/target"},
                "hypothesis": "Check the output", "expect": "A message"}

    verifier = Checks()
    diagnose = plan(version("a", "receive", publish="yes", receive="no"))
    propose = {"kind": "propose", "patch": "first", "cause": "Untrusted replacement",
               "evidence": [{"id": "E1", "line": 1}, {"id": "E2", "line": 1}]}
    turns = [diagnose, inspect("@original"), {**propose, "evidence": [{"id": "E3", "line": 1}]},
             propose, inspect("@candidate1"), {**propose, "patch": "revised"}]
    result = incident(turns, verifier=verifier)
    assert verifier.calls == [None, "first\n", "revised\n"] and result["status"] == "verified_repair"
    assert [a["patch"] for a in result["attempts"]] == verifier.calls[1:]
    assert "every required" in result["events"][2]["feedback"]
    assert result["diagnosis"]["cause"] == "Mismatch at receive"
    assert result["observations"]["E3"]["text"] == "1: original"
    assert result["observations"]["E4"]["text"] == "1: candidate"
    assert check(result) == 2
