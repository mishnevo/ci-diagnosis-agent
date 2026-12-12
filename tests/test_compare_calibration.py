import hashlib
import json
from statistics import median

import pytest

from ci_agent.incident_graph import IncidentGraph
from ci_agent.observations import read_json
from ci_agent.open_sources import Evidence, Revision
from experiments import compare_calibration as calibration, graph_pilot


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("development")
    for slot in ("a", "c"):
        graph_pilot.prepare(root / slot, slot)
        graph_pilot.write_graph(root / slot)
    return root


def test_freeze_medians_and_retain_unknowns_for_audit(prepared, monkeypatch):
    readers = []
    original = calibration.FactReader

    def track(*args):
        readers.append(original(*args))
        return readers[-1]

    # Sample i costs (i + 1) ms. Slot a has no published copies to compare.
    ticks = iter(t for i in range(32) for t in (i * 10**9, i * 10**9 + (i + 1) * 10**6))
    monkeypatch.setattr(calibration, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setattr(calibration, "FactReader", track)
    profile = calibration.calibrate((prepared / k for k in ("a", "c")), samples=2)
    assert json.loads(json.dumps(profile, allow_nan=False)) == profile
    assert len({id(r) for r in readers}) == len(profile["measurements"]) == 32
    assert profile["successful"] == {"contains": 12, "equals": 12, "same_bytes": 4}
    assert profile["seconds"]["same_bytes"] == 0.0305
    for op, seconds in profile["seconds"].items():
        known = [r["elapsed_ns"] for r in profile["measurements"] if r["op"] == op and r["known"]]
        assert seconds == median(known) / 1e9
    for key, source in zip(("a", "c"), profile["inputs"], strict=True):
        folder = prepared / key
        revision = Revision(folder / "project")
        assert not revision.git("status", "--porcelain")
        assert source["sha"] == revision.sha
        assert source["graph_sha256"] == hashlib.sha256((folder / "graph.json").read_bytes()).hexdigest()
        assert source["log_sha256"] == {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in (folder / "logs").iterdir()}


def test_missing_observations_and_failed_clock_never_generate_a_price(prepared, monkeypatch):
    with pytest.raises(ValueError, match="same_bytes"):
        calibration.calibrate([prepared / "a"], samples=1)
    monkeypatch.setattr(calibration, "perf_counter_ns", lambda: 10)
    with pytest.raises(ValueError, match="positive timing"):
        calibration.calibrate([prepared / "c"], samples=1)
    with pytest.raises(ValueError, match="development incidents"):
        calibration.calibrate([])


@pytest.mark.parametrize("samples", [True, -1, 0, 0.1])
def test_bad_repeat_count(samples):
    with pytest.raises(ValueError, match="positive number"):
        calibration.calibrate([], samples)


def test_tampered_logs_do_not_contribute(tmp_path):
    graph_pilot.prepare(tmp_path, "c")
    graph_pilot.write_graph(tmp_path)
    (tmp_path / "logs/produce.log").write_text("CI-TRANSFER produce {\"inventory\":{}}\n")
    profile = calibration.calibrate([tmp_path], samples=1)
    assert profile["successful"] == {"contains": 2, "equals": 3, "same_bytes": 1}


def test_apply_preserves_registry_and_rejects_bad_calibration_atomically(prepared):
    folder = prepared / "c"
    revision = Revision(folder / "project")
    evidence = Evidence((folder / "logs").iterdir())
    graph = IncidentGraph(read_json(folder / "graph.json"), revision, evidence)
    initial = graph.snapshot()
    profile = calibration.calibrate([folder], samples=1)
    assert calibration.apply_costs(graph, profile) is graph
    assert graph.snapshot() == {**initial, "costs": graph.costs}
    assert list(graph.costs) == [p.key for p in graph.probes] == initial["probe_order"]
    for probe in graph.probes:
        assert graph.costs[probe.key] == probe.seconds == profile["seconds"][graph.operations[probe.key]["op"]]
    costs, probes = graph.costs, graph.probes
    bad = [None, {}, {"version": True, "seconds": profile["seconds"]}, {"version": 1, "seconds": {}}]
    bad += [{"version": 1, "seconds": {"equals": 1, "contains": 2, "same_bytes": v}}
            for v in (None, "1", True, 0, float("nan"), float("inf"), 10**400)]
    for invalid in bad:
        with pytest.raises(ValueError):
            calibration.apply_costs(graph, invalid)
        assert graph.costs is costs and graph.probes is probes
