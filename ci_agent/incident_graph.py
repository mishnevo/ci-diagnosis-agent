"""Bind a declared CI graph to one incident without fetching logs or archives."""

import math
import re
from graphlib import CycleError, TopologicalSorter

from .check_evidence import validate_evidence
from .open_sources import clean, relative
from .selection import Probe


def _label(value, limit=256):
    if (not isinstance(value, str) or not 1 <= len(value) <= limit or not value.isprintable()
            or value != value.strip() or value != clean(value)):
        raise ValueError("Expected a bounded, public incident label")
    return value


def _scope(scope, revision, evidence):
    if (not isinstance(scope, dict) or set(scope) != {"repository", "sha", "run", "attempt"}
            or any(type(scope[k]) is not int or scope[k] < 1 for k in ("run", "attempt"))
            or scope["sha"] != revision.sha):
        raise ValueError("Expected graph scope for the exact revision, repository, run and attempt")
    _label(scope["repository"])
    remote = "run" in evidence.context
    if remote and (evidence.sha != revision.sha or
                   any(scope[k] != evidence.context[k] for k in ("repository", "run", "attempt"))):
        raise ValueError("Graph belongs to a different GitHub run or attempt")
    return remote


def _source(spec, remote, evidence):
    if not isinstance(spec, dict):
        raise ValueError("Invalid graph source")
    seconds = spec.get("seconds", 1)
    if type(seconds) not in (int, float) or not 0 < seconds <= 86400 or not math.isfinite(seconds):
        raise ValueError("Expected positive source time in seconds")
    kind = spec.get("kind")
    if kind == "file":
        if set(spec) - {"kind", "path", "seconds", "settings"} or not isinstance(spec.get("settings"), dict):
            raise ValueError("A file source requires declared settings")
        path = relative(_label(spec.get("path")))
        if not path.endswith((".json", ".toml")):
            raise ValueError("Only JSON and TOML settings are supported")
        return kind, path
    if kind not in ("log", "artifact", "junit"):
        raise ValueError("Unknown evidence type")
    name = _label(spec.get("name"))
    permitted = {"kind", "name", "seconds", "sha256"}
    if kind == "junit":
        if remote or "/" in name:
            raise ValueError("Expected a locally attached JUnit report name")
        permitted.add("tests")
        validate_evidence({"junit": {"path": name, "tests": spec.get("tests")}})
    else:
        permitted.add("items")
    if kind == "log":
        permitted.update(("stage", "signals"))
        _label(spec.get("stage"))
        signals = spec.get("signals", [])
        if not isinstance(signals, list) or len(signals) > 16:
            raise ValueError("Expected bounded log signals")
        for signal in signals:
            _label(signal)
    if set(spec) - permitted or not isinstance(spec.get("items", []), list):
        raise ValueError("Invalid inventory or test report source")
    internal = kind == "log" and name.startswith("@original/")
    if name.startswith("@") and not internal:
        raise ValueError("Candidate logs cannot serve as evidence of the original incident")
    if remote and not internal and (not name.isdecimal() or kind == "log" and name not in evidence.jobs):
        raise ValueError("Use a job or artifact ID from this attempt")
    if "sha256" in spec or not (remote or internal):
        if not re.fullmatch("[0-9a-f]{64}", _label(spec.get("sha256"))):
            raise ValueError("Local logs, reports and archives require a SHA-256 digest")
    return kind, name, spec.get("stage")


def _edges(rows, width, sources):
    seen = set()
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError("Expected a bounded list of graph edges")
    for row in rows:
        if (not isinstance(row, list) or len(row) != width or not all(isinstance(s, str) for s in row)
                or row[0] == row[1] or any(s not in sources for s in row[:2]) or tuple(row) in seen):
            raise ValueError("Invalid, repeated or unknown graph edge")
        seen.add(tuple(row))
        yield row


class IncidentGraph:
    """Sources identify jobs, inventories, test reports or settings, never pre-labelled causes."""

    def __init__(self, spec, revision, evidence):
        if (not isinstance(spec, dict) or set(spec) != {"version", "scope", "sources", "order", "transfers"}
                or type(spec["version"]) is not int or spec["version"] != 1):
            raise ValueError("Expected version 1 graph with scope, sources, order and transfers")
        self.scope, self.sources = spec["scope"], spec["sources"]
        remote = _scope(self.scope, revision, evidence)
        if not isinstance(self.sources, dict) or not 1 <= len(self.sources) <= 64:
            raise ValueError("Expected 1–64 graph sources")
        bindings, items = set(), {}
        for label, src in self.sources.items():
            if not re.fullmatch(r"[a-zA-Z0-9_./-]+", _label(label, 96)):
                raise ValueError("Use simple source IDs without colon separators")
            binding = _source(src, remote, evidence)
            if binding in bindings:
                raise ValueError("Each incident source must have a unique ID")
            bindings.add(binding)
            if src["kind"] in ("log", "artifact"):
                items[label] = {relative(_label(value)) for value in src.get("items", [])}

        self.order = list(_edges(spec["order"], 2, self.sources))
        transfers = list(_edges(spec["transfers"], 3, items))
        topology = TopologicalSorter()
        for parent, child, *_ in [*self.order, *transfers]:
            topology.add(child, parent)
        try:
            topology.prepare()
        except CycleError as exc:
            raise ValueError("Cyclic incident graph") from exc

        self.transfers = []
        for parent, child, item in transfers:
            relative(_label(item))
            items[parent].add(item)
            items[child].add(item)
            self.transfers.append({"from": parent, "to": child, "item": item,
                                   "state": "declared", "evidence": []})

        self.operations, self.costs = {}, {}
        # The operator's source order breaks ties. The model cannot reorder or price a probe.
        for label, source in self.sources.items():
            seconds = source.get("seconds", 1)
            for index, signal in enumerate(source.get("signals", [])):
                self._add(f"mentions:{label}:{index}", seconds, op="mentions", source=label, item=signal)
            if label in items:
                for item in sorted(items[label]):
                    self._add(f"contains:{label}:{item}", seconds, op="contains", source=label, item=item)
            elif source["kind"] == "junit":
                for test in sorted(source["tests"]):
                    self._add(f"passed:{label}:{_label(test, 512)}", seconds, op="passed", source=label, item=test)
            else:
                for path, target in sorted(source["settings"].items()):
                    self._add(f"equals:{label}:{_label(path)}", seconds, op="equals", source=label,
                              path=path, item=_label(target))
        for parent, child, item in transfers:
            seconds = sum(self.sources[k].get("seconds", 1) for k in (parent, child))
            self._add(f"same_bytes:{parent}:{child}:{item}", seconds, op="same_bytes",
                      source=parent, other=child, item=item)
        if not self.operations:
            raise ValueError("Graph contains no observable items, tests or settings")
        self.probes = tuple(Probe(k, seconds) for k, seconds in self.costs.items())
        self.origin = "github" if remote else "local"

    def _add(self, key, seconds, **operation):
        if key in self.operations or len(self.operations) >= 128:
            raise ValueError("Duplicate operation or more than 128 operations")
        self.operations[key] = operation
        self.costs[key] = seconds

    def snapshot(self):
        return {"version": 1, "origin": self.origin, "scope": self.scope, "sources": self.sources,
                "order": self.order, "transfers": self.transfers, "operations": self.operations,
                "probe_order": list(self.operations), "costs": self.costs}

    def bind(self, revision, evidence):
        """Reset observations between policies while retaining the calibrated probe costs."""
        graph = IncidentGraph({"version": 1, "scope": self.scope, "sources": self.sources,
                               "order": self.order, "transfers": [
                                   [e["from"], e["to"], e["item"]] for e in self.transfers]}, revision, evidence)
        if list(graph.operations.items()) != list(self.operations.items()):
            raise ValueError("Incident operations changed after binding")
        graph.costs, graph.probes = self.costs.copy(), self.probes
        return graph

    def update(self, facts, references):
        """Execution order is never proof of delivery. Equal inventories alone do not prove equal bytes."""
        for edge in self.transfers:
            a, b, item = edge["from"], edge["to"], edge["item"]
            keys = [f"contains:{a}:{item}", f"contains:{b}:{item}", f"same_bytes:{a}:{b}:{item}"]
            source, dest, match = (facts[k].value if k in facts else None for k in keys)
            edge["evidence"] = [references[k] for k in keys if k in facts and facts[k].value is not None]
            if match is not None:
                edge["state"] = "matching_bytes" if match == "yes" else "different_bytes"
            elif source == "no":
                edge["state"] = "missing_at_source"
            elif dest == "no":
                edge["state"] = "missing_at_destination"
            elif source == dest == "yes":
                edge["state"] = "present_at_both"
            elif source == "yes":
                edge["state"] = "source_only_observed"
            else:
                edge["state"] = "declared"
