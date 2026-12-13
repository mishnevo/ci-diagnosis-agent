"""Exercise the comparison protocol with real local evidence and recorded model turns."""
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
PUBLISH = f"contains:publish:{ITEM}"
RECEIVE = f"contains:receive:{ITEM}"


class RecordingReplay(Replay):
    def __init__(self, turns):
        super().__init__(turns)
        self.requests = []

    def complete(self, messages, max_output, timeout):
        self.requests.append(json.loads(messages[-1]["content"]))
        return super().complete(messages, max_output, timeout)


@pytest.fixture
def incident(tmp_path):
    revision = SimpleNamespace(sha="a" * 40, base=None)
    scope = {"repository": "local/project", "run": 1, "attempt": 1, "sha": revision.sha}
    sources = {}
    for stage, inventory in (("publish", {ITEM: "b" * 64}), ("receive", {})):
        path = tmp_path / f"{stage}.log"
        path.write_text(f"CI-TRANSFER {stage} " + json.dumps({"inventory": inventory}))
        sources[stage] = {"kind": "log", "name": path.name, "stage": stage,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    evidence = Evidence(tmp_path.glob("*.log"))
    graph = IncidentGraph({"version": 1, "scope": scope, "sources": sources,
                           "order": [["publish", "receive"]], "transfers": [["publish", "receive", ITEM]]},
                          revision, evidence)
    packet = {"sha": revision.sha, "operations": graph.operations, "locations": ["publish", "receive"]}

    def run(turns, *, policy="adaptive", ablation=None, override=None, verifier=None):
        replay = RecordingReplay(turns)
        report = investigate(revision, evidence, Adviser(replay), Budget(max_tokens=64000, max_model_calls=5),
                             symptom="Missing package", policy=policy, graph=graph, verifier=verifier,
                             comparison={**packet, **(override or {})}, ablation=ablation)
        return report, replay.requests

    return run


def plan(key, location, cause, **predictions):
    return {"kind": "plan", "version": 1,
            "probes": [{"id": name, "op": "contains", "source": name, "item": ITEM} for name in predictions],
            "hypotheses": [{"id": key, "cause": cause, "location": location,
                            "predictions": {k: [v] for k, v in predictions.items()}, "required": list(predictions)}]}


def test_no_memory_rechecks_required_fact_and_replays_both_observations(incident):
    turns = [plan("h1", "publish", "Package not published", publish="no"),
             plan("h2", "receive", "Package lost in transit", publish="yes", receive="no")]
    normal, _ = incident(turns)
    report, requests = incident(turns, ablation="memory")
    assert normal["status"] == report["status"] == "diagnosis_only"
    assert [step["probe"] for step in normal["trace"]] == [PUBLISH, RECEIVE]
    assert [step["probe"] for step in report["trace"]] == [PUBLISH, PUBLISH, RECEIVE]
    assert report["trace"][0]["rejected"] == {"h1": [PUBLISH]}
    assert report["usage"]["probes"] == 3 and report["references"] == {PUBLISH: "E2", RECEIVE: "E3"}
    assert {e["id"] for e in report["diagnosis"]["evidence"]} == {"E2", "E3"}
    second = requests[1]
    assert second["facts"] == {}
    context = second["context"]
    assert not {"known", "rejected", "references"}.intersection(context)
    assert context["observed_text"] == [report["observations"]["E1"]["text"]]
    assert context["transfers"] == requests[0]["context"]["transfers"]
    saved = json.loads(json.dumps(report))
    assert check(saved) == 3
    saved["trace"][1]["observation"] = "E1"
    with pytest.raises(ValueError, match="observation"):
        check(saved)


def test_no_graph_removes_edges_but_preserves_operations_and_costs(incident):
    turns = [plan("h", "receive", "Package lost in transit", publish="yes", receive="no")]
    flat, (request,) = incident(turns, ablation="graph")
    normal, (control,) = incident(turns)
    assert normal["status"] == flat["status"] == "diagnosis_only"
    for field in ("order", "transfers"):
        assert control["context"][field] and normal["graph"][field]
        assert request["context"][field] == flat["graph"][field] == []
    assert request["operations"] == control["operations"] == request["context"]["comparison"]["operations"]
    assert f"same_bytes:publish:receive:{ITEM}" in request["operations"]
    for field in ("costs", "operations", "probe_order"):
        assert flat["graph"][field] == normal["graph"][field]
    assert check(flat) == 2


def test_model_can_inspect_and_cite_the_same_catalogued_fact(incident):
    inspect = {"kind": "inspect", "tool": "fact", "args": {"key": RECEIVE},
               "hypothesis": "Package missing at destination", "expect": "Not present in the complete inventory"}
    diagnose = {"kind": "diagnose", "location": "receive", "cause": "Package missing at destination",
                "evidence": [{"id": "E1", "line": 1}]}
    report, requests = incident([inspect, diagnose], policy="model")
    planned, _ = incident([plan("h", "receive", diagnose["cause"], receive="no")])
    assert report["status"] == "diagnosis_only" and report["usage"]["probes"] == 1
    assert requests[0]["incident"]["comparison"]["operations"] == planned["graph"]["operations"]
    observation = report["observations"]["E1"]
    assert observation["tool"] == "fact" and observation["args"] == {"key": RECEIVE}
    assert "probe" not in observation and "trace" not in report
    assert observation["fact"] == planned["observations"]["E1"]["fact"]
    assert observation["fact"]["value"] == "no" and observation["complete"]
    assert requests[1]["history"][0]["text"] == observation["text"]
    assert report["diagnosis"]["evidence"] == planned["diagnosis"]["evidence"]


def test_model_cannot_invent_a_fact_key(incident):
    inspect = {"kind": "inspect", "tool": "fact", "args": {"key": "contains:receive:private.jar"},
               "hypothesis": "A different package arrived", "expect": "An unexpected file"}
    report, _ = incident([inspect, {"kind": "stop", "reason": "No matching operation"}], policy="model")
    assert report["status"] == "insufficient_evidence" and not report["observations"]
    assert "comparison.operations" in report["events"][0]["feedback"]


@pytest.mark.parametrize("override", [{"sha": "c" * 40}, {"operations": {}}])
def test_comparison_must_match_the_bound_incident(incident, override):
    with pytest.raises(ValueError, match="Comparison packet"):
        incident([], override=override)


@pytest.mark.parametrize("policy", ["model", "adaptive"])
def test_location_details_survive_confirmation_but_cannot_replace_it(incident, policy):
    verifier = SimpleNamespace(
        contract=SimpleNamespace(target="receive", editable=[], protected=[]),
        run=lambda *_: {"checks": [{"name": "receive", "state": "failed", "matches_failure": True}]},
    )
    packet = {"stages": ["publish", "receive"], "files": ["ci.json"],
              "locations": ["publish", "receive", "ci.json"]}
    first = ({"kind": "inspect", "tool": "fact", "args": {"key": RECEIVE},
              "hypothesis": "Package missing", "expect": "Not present"}
             if policy == "model" else plan("h", "receive", "Package missing", receive="no"))
    action = {"kind": "diagnose", "location": "receive", "cause": "Evidence found",
              "evidence": [{"id": "E1", "line": 1}],
              "localization": {"stage": "receive", "file": "ci.json", "symbol": "target"}}
    conflict = ({**action, "localization": {"stage": "publish"}} if policy == "model"
                else {**action, "location": "publish", "localization": {"stage": "publish"}})
    report, _ = incident([first, conflict, action, action], policy=policy, override=packet, verifier=verifier)
    assert report["status"] == "diagnosis_only"
    assert report["diagnosis"]["location"] == "receive"
    assert report["diagnosis"]["localization"] == action["localization"]
    assert "feedback" in report["events"][1]
    if policy == "adaptive":
        assert report["diagnosis"]["cause"] == "Package missing"
        assert "localization" not in report["context"]["confirmed"]
