import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ci_agent.graph_sources import FactReader
from ci_agent.incident_graph import IncidentGraph
from ci_agent.investigation import Budget
from ci_agent.observations import read_json, write_json
from ci_agent.open_plan import parse_plan, request_plan
from ci_agent.open_sources import MAX_TEXT, Evidence, Revision
from ci_agent.selection import Fact
from experiments import graph_pilot
from experiments.compare_calibration import apply_costs, calibrate


REVISION = SimpleNamespace(sha="a" * 40)
TEST = "ContractTest#test_ties"
KEY = f"passed:ties:{TEST}"
OP = {"op": "passed", "source": "ties", "item": TEST}
CASE = b'<testcase classname="ContractTest" name="test_ties"/>'
XML = b"<testsuite>" + CASE + b"</testsuite>"


def source(data=XML):
    return {"kind": "junit", "name": "ties.xml", "tests": [TEST],
            "sha256": hashlib.sha256(data).hexdigest()}


def spec(data=XML):
    return {"version": 1, "scope": {"repository": "a/b", "run": 1, "attempt": 1, "sha": REVISION.sha},
            "sources": {"ties": source(data)}, "order": [], "transfers": []}


def test_only_declared_tests_are_observable_and_one_report_is_read_once(tmp_path):
    payload = b"""<testsuites><testsuite tests="5" failures="1" errors="1" skipped="1">
        <testcase classname="ContractTest" name="test_ties"/>
        <testcase classname="OtherTest" name="test_ties"><failure>private detail</failure></testcase>
        <testcase classname="OtherTest" name="error"><error message="private detail"/></testcase>
        <testcase classname="OtherTest" name="skip"><skipped/></testcase>
        <testcase classname="OtherTest" name="undeclared"/>
    </testsuite></testsuites>"""
    report = tmp_path / "ties.xml"
    report.write_bytes(payload)
    evidence = Evidence([report])
    evidence.log = Mock(wraps=evidence.log)
    expected = {TEST: "yes", "OtherTest#test_ties": "no", "OtherTest#error": "no",
                "OtherTest#skip": None, "OtherTest#missing": None}
    config = spec(payload)
    config["sources"]["ties"]["tests"] = list(expected)
    graph = IncidentGraph(config, REVISION, evidence)
    assert graph.operations[KEY] == OP
    assert list(graph.operations) == [f"passed:ties:{name}" for name in sorted(expected)]
    reader = FactReader(REVISION, evidence, graph.sources, {})
    assert reader.read({**OP, "item": "OtherTest#undeclared"}).value is None
    evidence.log.assert_not_called()
    for name, value in expected.items():
        fact = reader.read(graph.operations[f"passed:ties:{name}"])
        assert (fact.source, fact.value) == ("ties", value)
        assert "private detail" not in repr(fact)
    evidence.log.assert_called_once_with(report.name)


@pytest.mark.parametrize("data", [
    b"broken XML", b"\xff", b"<!DOCTYPE testsuite>" + XML, b" " * MAX_TEXT + XML,
    XML.replace(CASE, CASE + CASE), XML.replace(CASE, CASE.replace(b'/>', b'><failure/><error/></testcase>')),
    XML.replace(b"<testsuite>", b'<testsuite tests="2">'),
], ids=["xml", "encoding", "doctype", "size", "duplicate", "ambiguity", "totals"])
def test_invalid_reports_are_unknown(data):
    evidence = Mock()
    evidence.log.return_value = data
    graph = IncidentGraph(spec(data), REVISION, Evidence())
    assert FactReader(REVISION, evidence, graph.sources, {}).read(OP).value is None


def test_missing_or_changed_report_is_unknown(tmp_path):
    graph = IncidentGraph(spec(), REVISION, Evidence())
    assert FactReader(REVISION, Evidence(), graph.sources, {}).read(OP).value is None
    report = tmp_path / "ties.xml"
    report.write_bytes(XML + b"\n")
    fact = FactReader(REVISION, Evidence([report]), graph.sources, {}).read(OP)
    assert fact.value is None and "SHA-256" in fact.detail


@pytest.mark.parametrize("bad", [
    {"tests": []}, {"tests": [TEST, TEST]}, {"tests": ["test_ties"]}, {"tests": ["x#y#z"]},
    {"name": "../ties.xml"}, {"name": "@original/ties.xml"}, {"items": []}, {"sha256": "abc"},
])
def test_bad_declaration(bad):
    config = spec()
    config["sources"]["ties"].update(bad)
    with pytest.raises(ValueError):
        IncidentGraph(config, REVISION, Evidence())


def test_junit_requires_a_digest_and_local_evidence_and_cannot_transfer_files():
    config = spec()
    del config["sources"]["ties"]["sha256"]
    with pytest.raises(ValueError):
        IncidentGraph(config, REVISION, Evidence())
    remote = SimpleNamespace(sha=REVISION.sha, context=spec()["scope"])
    with pytest.raises(ValueError):
        IncidentGraph(spec(), REVISION, remote)
    config = spec()
    config["sources"]["bundle"] = {"kind": "artifact", "name": "a.zip", "sha256": "a" * 64}
    config["transfers"] = [["bundle", "ties", "file.jar"]]
    with pytest.raises(ValueError):
        IncidentGraph(config, REVISION, Evidence())


def test_plan_can_predict_only_a_catalogued_test():
    graph = IncidentGraph(spec(), REVISION, Evidence())
    reply = {"version": 1, "kind": "plan", "probes": [{"id": "p", **OP}],
             "hypotheses": [{"id": "h", "location": "ties", "cause": "Broken tie handling.",
                             "predictions": {"p": ["no"]}, "required": ["p"]}]}
    adviser = Mock()
    adviser.ask.return_value = reply, {"status": "received"}
    inputs = {"operations": graph.operations, "locations": graph.sources}
    plan, _ = request_plan(adviser, **inputs, symptom="Failed", budget=Budget(), facts={})
    assert plan.probes == (KEY,) and plan.hypotheses[0].predictions == {KEY: ("no",)}
    assert "passed" in adviser.ask.call_args.args[1]["operation_notes"]
    reply["probes"][0]["item"] = "OtherTest#test_ties"
    with pytest.raises(ValueError):
        parse_plan(reply, **inputs)


def test_calibrate_and_rebind_with_clean_observations(tmp_path):
    graph_pilot.prepare(tmp_path, "c")
    path = graph_pilot.write_graph(tmp_path)
    report = tmp_path / "logs" / "ties.xml"
    report.write_bytes(XML)
    config = read_json(path)
    config["sources"]["ties"] = source()
    write_json(path, config)
    profile = calibrate([tmp_path], samples=2)
    assert profile["successful"]["passed"] == 2 and profile["seconds"]["passed"] > 0
    assert profile["inputs"][0]["log_sha256"][report.name] == source()["sha256"]
    revision = Revision(tmp_path / "project")
    evidence = Evidence((tmp_path / "logs").iterdir())
    graph = apply_costs(IncidentGraph(config, revision, evidence), profile)
    key = next(k for k in graph.operations if k.startswith("same_bytes:"))
    graph.update({key: Fact("yes", "produce + publish")}, {key: "E1"})
    bound = graph.bind(revision, evidence)
    assert bound.costs == graph.costs and bound.costs is not graph.costs
    assert bound.probes == graph.probes and bound.costs[KEY] == profile["seconds"]["passed"]
    assert graph.transfers[0]["state"] == "matching_bytes"
    assert all(t["state"] == "declared" and not t["evidence"] for t in bound.transfers)
