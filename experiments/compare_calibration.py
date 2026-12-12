"""Freeze local operation costs on development inputs before comparing policies."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from ci_agent.check_evidence import _read
from ci_agent.graph_sources import FactReader
from ci_agent.incident_graph import IncidentGraph
from ci_agent.open_sources import MAX_TEXT, Evidence, Revision
from ci_agent.selection import Probe


def _inputs(folder):
    revision = Revision(folder / "project")
    raw = _read(folder, "graph.json", MAX_TEXT)
    logs = folder / "logs"
    if logs.is_symlink():
        raise ValueError("Calibration requires a local log directory")
    graph = IncidentGraph(json.loads(raw), revision, Evidence())
    names = {s["name"] for s in graph.sources.values() if s["kind"] in ("log", "junit")}
    evidence = Evidence(p for p in (logs.iterdir() if logs.exists() else ())
                        if p.name in names and not p.is_symlink() and p.is_file())
    # The hashed graph also binds each declared local log digest. FactReader
    # checks those digests before an observation can contribute to the median.
    digests = {}
    for name in sorted(names):
        try:
            digests[name] = hashlib.sha256(evidence.log(name)).hexdigest()
        except (ValueError, OSError):
            digests[name] = None
    source = {"sha": revision.sha, "graph_sha256": hashlib.sha256(raw).hexdigest(), "log_sha256": digests}
    return revision, evidence, graph, source


def calibrate(folders, samples=5, *, allow_partial=False):
    """Time individual reads with a fresh reader, retaining unknowns only for audit."""
    if type(samples) is not int or samples < 1:
        raise ValueError("Expected a positive number of calibration samples")
    inputs, measurements, durations = [], [], {}
    for index, folder in enumerate(folders):
        revision, evidence, graph, source = _inputs(Path(folder))
        inputs.append(source)
        for key, operation in graph.operations.items():
            kind = operation["op"]
            valid = durations.setdefault(kind, [])
            for number in range(1, samples + 1):
                reader = FactReader(revision, evidence, graph.sources, {})
                start = perf_counter_ns()
                fact = reader.read(operation)
                ns = perf_counter_ns() - start
                known = fact.value in ("yes", "no")
                measurements.append({"input": index, "probe": key, "op": kind, "sample": number,
                                     "elapsed_ns": ns, "known": known})
                if known and ns > 0:
                    valid.append(ns)
    if not inputs:
        raise ValueError("Calibration requires development incidents")
    missing = [kind for kind, values in durations.items() if not values]
    if missing and not allow_partial:
        raise ValueError("No positive timing for a known observation of " + ", ".join(missing))
    return {"version": 1, "clock": "perf_counter_ns", "samples": samples, "inputs": inputs,
            "measurements": measurements, "successful": {k: len(v) for k, v in durations.items()},
            "seconds": {k: median(v) / 1e9 for k, v in durations.items() if v}}


def apply_costs(graph, calibration):
    """Validate all costs before replacing either representation. Preserve tie order."""
    if (not isinstance(calibration, dict) or type(calibration.get("version")) is not int
            or calibration["version"] != 1 or not isinstance(calibration.get("seconds"), dict)):
        raise ValueError("Expected a version 1 operation calibration")
    costs = {}
    for key, operation in graph.operations.items():
        kind = operation["op"]
        seconds = calibration["seconds"].get(kind)
        if type(seconds) not in (int, float) or not 0 < seconds <= 86400 or not math.isfinite(seconds):
            raise ValueError(f"Missing or invalid calibrated duration for {kind}")
        costs[key] = seconds
    probes = tuple(Probe(p.key, costs[p.key], p.answers) for p in graph.probes)
    graph.costs, graph.probes = costs, probes
    return graph
