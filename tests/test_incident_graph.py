import io
from types import SimpleNamespace
from unittest.mock import Mock, call
from zipfile import ZipFile

import pytest

from ci_agent.actions_transfer import ActionsAPI
from ci_agent.graph_sources import FactReader
from ci_agent.incident_graph import IncidentGraph
from ci_agent.open_sources import Evidence, RunEvidence
from ci_agent.selection import Fact, Probe


SHA = "a" * 40
ITEM = "app.jar"
BUILD = f"contains:build:{ITEM}"
BUNDLE = f"contains:bundle:{ITEM}"
MATCH = f"same_bytes:build:bundle:{ITEM}"
REVISION = SimpleNamespace(sha=SHA)


@pytest.fixture
def spec():
    return {
        "version": 1, "scope": {"repository": "a/b", "run": 9, "attempt": 2, "sha": SHA},
        "sources": {
            "build": {"kind": "log", "name": "11", "stage": "produce", "seconds": 2},
            "bundle": {"kind": "artifact", "name": "21", "seconds": 3},
            "consumer": {"kind": "log", "name": "11", "stage": "consume", "items": [ITEM]},
            "config": {"kind": "file", "path": "ci.toml", "settings": {"build.name": ITEM}, "seconds": 0.5},
        },
        "order": [["build", "consumer"]],
        "transfers": [["build", "bundle", ITEM]],
    }


@pytest.fixture
def run():
    api = Mock(spec=ActionsAPI)
    current = {"id": 9, "run_attempt": 2, "repository": {"full_name": "a/b"}, "head_sha": SHA,
               "run_started_at": "2026-01-02T00:00:00Z"}
    latest = {**current, "run_attempt": 3, "run_started_at": "2026-01-03T00:00:00Z"}
    api.metadata.side_effect = {"runs/9": latest, "runs/9/attempts/2": current,
                                "runs/9/attempts/3": latest}.__getitem__
    job = {"id": 11, "run_id": 9, "run_attempt": 2, "head_sha": SHA}
    archive = {"id": 21, "name": "bundle", "created_at": current["run_started_at"],
               "workflow_run": {"id": 9, "head_sha": SHA}}
    api.listing.side_effect = [
        [job, {**job, "id": 12, "run_attempt": 3}, {**job, "id": 13, "run_id": 8},
         {**job, "id": 14, "head_sha": "b" * 40}],
        [archive, {**archive, "id": 22, "created_at": latest["run_started_at"]},
         {**archive, "id": 23, "created_at": "2026-01-01T23:59:59Z"},
         {**archive, "id": 24, "workflow_run": {"id": 8, "head_sha": SHA}},
         {**archive, "id": 25, "workflow_run": {"id": 9, "head_sha": "b" * 40}},
         {**archive, "id": 26, "workflow_run": {"id": 9, "head_sha": SHA, "run_attempt": 3}}],
    ]
    return RunEvidence(api, "a/b", 9, 2, SHA)


def test_github_reads_only_requested_evidence_from_selected_attempt(spec, run):
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr(ITEM, b"jar")
    run.api.get.side_effect = {"jobs/11/logs": b'CI-TRANSFER produce {"inventory":{}}',
                               "artifacts/21/zip": payload.getvalue()}.__getitem__
    graph = IncidentGraph(spec, REVISION, run)
    reader = FactReader(REVISION, run, graph.sources, {})
    assert graph.snapshot()["origin"] == "github"
    run.api.get.assert_not_called()
    assert reader.read(graph.operations[BUILD]).value == "no"
    run.api.get.assert_called_once_with("jobs/11/logs")
    run.api.listing.assert_called_once_with("runs/9/attempts/2/jobs", "jobs")
    assert reader.read(graph.operations[BUNDLE]).value == "yes"
    assert run.api.listing.call_args == call("runs/9/artifacts", "artifacts")
    assert run.api.get.call_args_list == [call("jobs/11/logs"), call("artifacts/21/zip")]


@pytest.mark.parametrize("field,value", [
    ("repository", "a/c"), ("run", 8), ("attempt", 3), ("sha", "b" * 40),
])
def test_github_rejects_graph_for_another_incident(spec, run, field, value):
    spec["scope"][field] = value
    # Even if the local checkout matches the graph, GitHub evidence must match too.
    with pytest.raises(ValueError):
        IncidentGraph(spec, SimpleNamespace(sha=spec["scope"]["sha"]), run)
    run.api.get.assert_not_called()


@pytest.mark.parametrize("job", ["12", "13", "14", "build.log"])
def test_foreign_job_is_rejected_at_binding(spec, run, job):
    spec["sources"]["build"]["name"] = job
    with pytest.raises(ValueError):
        IncidentGraph(spec, REVISION, run)
    run.api.get.assert_not_called()


@pytest.mark.parametrize("archive", ["22", "23", "24", "25", "26"])
def test_foreign_artifact_is_unknown_without_download(spec, run, archive):
    spec["sources"]["bundle"]["name"] = archive
    graph = IncidentGraph(spec, REVISION, run)
    reader = FactReader(REVISION, run, graph.sources, {})
    assert reader.read(graph.operations[BUNDLE]).value is None
    run.api.get.assert_not_called()


@pytest.fixture
def local(spec):
    for source in spec["sources"].values():
        if source["kind"] != "file":
            source["sha256"] = "d" * 64
    return spec


def test_order_alone_never_creates_a_transfer_or_byte_comparison(local):
    graph = IncidentGraph(local, REVISION, Evidence())
    snapshot = graph.snapshot()
    assert snapshot["origin"] == "local" and snapshot["scope"] == local["scope"]
    assert snapshot["sources"] == local["sources"]
    assert snapshot["order"] == [["build", "consumer"]]
    assert snapshot["transfers"] == [{"from": "build", "to": "bundle", "item": ITEM,
                                      "state": "declared", "evidence": []}]
    assert graph.probes == (Probe(BUILD, 2), Probe(BUNDLE, 3), Probe(f"contains:consumer:{ITEM}", 1),
                            Probe("equals:config:build.name", 0.5), Probe(MATCH, 5))


@pytest.mark.parametrize("match,expected", [("yes", "matching_bytes"), ("no", "different_bytes")])
def test_transfer_states_cite_only_relevant_known_facts(local, match, expected):
    graph = IncidentGraph(local, REVISION, Evidence())
    refs = {BUILD: "E1", BUNDLE: "E2", MATCH: "E3", f"contains:consumer:{ITEM}": "E4"}
    facts = {f"contains:consumer:{ITEM}": Fact("yes", "consumer")}
    for key, value, state, evidence in [
        (BUILD, "yes", "source_only_observed", ["E1"]),
        (BUNDLE, "yes", "present_at_both", ["E1", "E2"]),
        (MATCH, None, "present_at_both", ["E1", "E2"]),
        (MATCH, match, expected, ["E1", "E2", "E3"]),
    ]:
        facts[key] = Fact(value, graph.operations[key]["source"])
        graph.update(facts, refs)
        edge, = graph.snapshot()["transfers"]
        assert (edge["state"], edge["evidence"]) == (state, evidence)


@pytest.mark.parametrize("key,state", [(BUILD, "missing_at_source"), (BUNDLE, "missing_at_destination")])
def test_missing_inventory_item_localizes_the_gap(local, key, state):
    graph = IncidentGraph(local, REVISION, Evidence())
    graph.update({key: Fact("no", graph.operations[key]["source"])}, {key: "E1"})
    assert graph.transfers[0]["state"] == state


@pytest.mark.parametrize("source", ["build", "bundle"])
def test_local_log_and_archive_must_be_pinned(local, source):
    del local["sources"][source]["sha256"]
    with pytest.raises(ValueError):
        IncidentGraph(local, REVISION, Evidence())


@pytest.mark.parametrize("source,change", [
    ("bundle", {"sha256": "z" * 64}),
    ("consumer", {"name": "@candidate1/build"}), ("consumer", {"stage": "produce"}),
    ("bundle", {"seconds": True}), ("config", {"path": "../ci.toml"}),
])
def test_invalid_local_sources(local, source, change):
    local["sources"][source].update(change)
    with pytest.raises(ValueError):
        IncidentGraph(local, REVISION, Evidence())


@pytest.mark.parametrize("field,value", [
    ("scope", {"repository": "a/b", "run": 9, "attempt": 2, "sha": "b" * 40}),
    ("order", [["bundle", "build"]]),  # Cycle through a transfer edge.
    ("order", [["build", "consumer"]] * 2),
    ("transfers", [["build", "unknown", ITEM]]),
    ("transfers", [["config", "bundle", ITEM]]),
    ("transfers", [["build", "bundle", "../app.jar"]]),
])
def test_invalid_local_graph(local, field, value):
    local[field] = value
    with pytest.raises(ValueError):
        IncidentGraph(local, REVISION, Evidence())
