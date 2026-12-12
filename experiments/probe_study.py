"""Synthetic diagnostic control. Enumerate every registration order, with no live model."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET

from ci_agent.adviser import Adviser
from ci_agent.incident_graph import IncidentGraph
from ci_agent.investigation import Budget
from ci_agent.observations import write_json
from ci_agent.open_investigation import Replay, investigate
from ci_agent.open_sources import Evidence, Revision
from .check_trace import check
from .open_transfer import _git


COMPONENTS = ("core", "workers", "web", "docs")
LAYOUTS = ("cumulative", "independent")
LIMITS = (2, len(COMPONENTS))
POLICIES = ("fixed", "adaptive")
TEST = "Release#test_versions"


def _incident(project, defect):
    """All four one-change snapshots share the same healthy parent."""
    project.mkdir()
    _git(project, "init", "-q", "--initial-branch=main")
    for value, message in (("2.0", "Reference release"), ("1.0", "Prepare release")):
        versions = dict.fromkeys(COMPONENTS, "2.0")
        versions[defect] = value
        write_json(project / "release.json", versions)
        _git(project, "add", "--", "release.json")
        _git(project, "commit", "-qm", message)
    return Revision(project)


def _test(release, components):
    """Record the outcome of a contract test against a committed release manifest."""
    class Release(unittest.TestCase):
        def test_versions(self):
            self.assertEqual({c: release[c] for c in components}, dict.fromkeys(components, "2.0"))

    result = Release("test_versions").run()
    if result.errors or result.testsRun != 1:
        raise ValueError("Release contract test could not execute")
    suite = ET.Element("testsuite", tests="1")
    case = ET.SubElement(suite, "testcase", classname="Release", name="test_versions")
    if result.failures:
        ET.SubElement(case, "failure").text = "Release contains a stale component"
    return ET.tostring(suite)


def _record(folder, revision, layout):
    folder.mkdir()
    release = json.loads(revision.file("release.json"))
    sources = {}
    for i, stage in enumerate(COMPONENTS):
        batch = COMPONENTS[:i + 1] if layout == "cumulative" else (stage,)
        data = _test(release, batch)
        path = folder / f"{stage}.xml"
        path.write_bytes(data)
        sources[stage] = {"kind": "junit", "tests": [TEST], "name": path.name,
                          "sha256": hashlib.sha256(data).hexdigest(), "seconds": 1}
    return sources, Evidence(sorted(folder.glob("*.xml")))


def _plan(layout):
    """Predict all single defects before reading any reports. Do not label the incident."""
    probes = [{"id": c, "op": "passed", "source": c, "item": TEST} for c in COMPONENTS]
    hypotheses = []
    for i, component in enumerate(COMPONENTS):
        # For cumulative checks require both sides of the first failure boundary.
        required = [component]
        affected = {component}
        if layout == "cumulative":
            affected.update(COMPONENTS[i + 1:])
            if i:
                required.append(COMPONENTS[i - 1])
        hypotheses.append({"id": f"h{i}", "cause": f"Stale release version in {component}.",
                           "location": component, "required": required,
                           "predictions": {c: ["no" if c in affected else "yes"] for c in COMPONENTS}})
    return {"kind": "plan", "version": 1, "probes": probes, "hypotheses": hypotheses}


def _trial(revision, evidence, graph, plan, policy, limit):
    report = investigate(revision, evidence, Adviser(Replay([plan])),
                         Budget(max_probes=limit, max_model_calls=1, max_tokens=32000),
                         symptom="Release version check failed", policy=policy, graph=graph)
    if (report["status"] not in ("diagnosis_only", "budget_exhausted")
            or check(report) != report["usage"]["probes"] or len(report["plans"]) != 1
            or any(step["fact"]["value"] is None for step in report["trace"])):
        raise ValueError("Plan, evidence or trace is invalid")
    return report


def _summarize(rows):
    summary = {"series": "synthetic_control", "provider": "replay", "phase": "diagnosis_only",
               "family": "release_version_drift", "scenarios": len(COMPONENTS), "runs": len(rows),
               "orders_per_scenario": math.factorial(len(COMPONENTS)),
               "equal_probe_costs": True, "layouts": {}, "paired": {}}
    for layout, limit in itertools.product(LAYOUTS, LIMITS):
        group = [row for row in rows if row["layout"] == layout and row["limit"] == limit]
        policies, indexed = {}, {}
        for policy in POLICIES:
            trials = [row for row in group if row["policy"] == policy]
            indexed[policy] = {(r["scenario"], r["order_id"]): r for r in trials}
            policies[policy] = {"runs": len(trials), "confirmed": sum(r["confirmed"] for r in trials),
                                "correct": sum(r["correct"] for r in trials),
                                "exhausted": sum(r["status"] == "budget_exhausted" for r in trials),
                                "correct_by_defect": {c: sum(r["correct"] for r in trials if r["defect"] == c)
                                                      for c in COMPONENTS},
                                "mean_probes_by_defect": {c: fmean(r["probes"] for r in trials if r["defect"] == c)
                                                          for c in COMPONENTS},
                                "mean_probes": fmean(r["probes"] for r in trials)}
        summary["layouts"].setdefault(layout, {})[str(limit)] = policies
        # Compare lengths only when both policies reached the right conclusion.
        pairs = [(fixed, indexed["adaptive"][key]) for key, fixed in indexed["fixed"].items()]
        both = [(f, a) for f, a in pairs if f["correct"] and a["correct"]]
        summary["paired"].setdefault(layout, {})[str(limit)] = {
            "both_correct": len(both),
            "only_fixed_correct": sum(f["correct"] and not a["correct"] for f, a in pairs),
            "only_adaptive_correct": sum(a["correct"] and not f["correct"] for f, a in pairs),
            "neither_correct": sum(not f["correct"] and not a["correct"] for f, a in pairs),
            "adaptive_shorter_if_both_correct": sum(a["probes"] < f["probes"] for f, a in both),
            "adaptive_longer_if_both_correct": sum(a["probes"] > f["probes"] for f, a in both),
            "same_length_if_both_correct": sum(a["probes"] == f["probes"] for f, a in both),
        }
    return summary


def _markdown(summary):
    orders = summary["orders_per_scenario"]
    lines = ["# Как порядок запросов влияет на локализацию сбоя", "",
             "Синтетическая проверка механизма выбора наблюдений. В четырёх ревизиях манифеста релиза "
             "поочерёдно устаревает один компонент. В каждой схеме все ревизии проверяются с одним "
             "заранее заданным планом Replay и равной стоимостью запросов. Качество модели и "
             "исправление кода здесь не оцениваются.", "",
             "Четыре позиции ошибки и 4! = 24 порядка регистрации дают 96 пар на каждый лимит и схему. "
             "Перестановки не увеличивают число дефектов. Успех означает, что агент подтвердил диагноз "
             "свидетельствами и точно указал компонент. Среднее число запросов при полном бюджете "
             "равно сумме чтений, делённой на число запусков соответствующего режима.", ""]
    for layout, title in (("cumulative", "Каждая проверка охватывает все компоненты до неё включительно"),
                          ("independent", "Каждая проверка охватывает только свой компонент")):
        short, full = (summary["layouts"][layout][str(limit)] for limit in LIMITS)
        lines.extend([f"## {title}", "",
                      "| Дефект | Успехи при лимите 2, fixed | Успехи при лимите 2, adaptive | "
                      "Чтений при лимите 4, fixed | Чтений при лимите 4, adaptive |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for component in (*COMPONENTS, None):
            outcomes, means = [], []
            for policy in POLICIES:
                s, f = short[policy], full[policy]
                hits = s["correct_by_defect"][component] if component else s["correct"]
                outcomes.append(f"{hits}/{orders if component else s['runs']}")
                mean = f["mean_probes_by_defect"][component] if component else f["mean_probes"]
                means.append(f"{mean:.4f}".replace(".", ","))
            lines.append("| " + " | ".join([component or "Все", *outcomes, *means]) + " |")
        pairs = summary["paired"][layout][str(max(LIMITS))]
        fixed, adaptive = (full[p]["mean_probes"] for p in POLICIES)
        reduction = f"{100 * (fixed - adaptive) / fixed:.2f}".replace(".", ",")
        lines.extend(["", f'При лимите 4 оба режима верно подтвердили диагноз в {pairs["both_correct"]} парах. '
                      f'Относительное сокращение числа чтений (fixed − adaptive) / fixed составило {reduction} %.', "",
                      "| В adaptive меньше чтений | Поровну | В adaptive больше чтений |", "| ---: | ---: | ---: |",
                      f'| {pairs["adaptive_shorter_if_both_correct"]} | {pairs["same_length_if_both_correct"]} | '
                      f'{pairs["adaptive_longer_if_both_correct"]} |', ""])
        if layout == "cumulative":
            lines.extend(["На первом шаге adaptive проверяет workers, разделяя четыре версии на две пары. "
                          "Для подтверждения сбоя docs ещё требуются успешная проверка web и неуспешная docs. "
                          "При лимите 2 агент не может получить оба свидетельства. В фиксированном порядке "
                          "эти две проверки иногда доступны уже на первых шагах.", ""])
    return "\n".join(lines)


def run(out):
    out.mkdir(parents=True)
    rows = []
    plans = {layout: _plan(layout) for layout in LAYOUTS}
    with tempfile.TemporaryDirectory() as work, gzip.open(out / "traces.jsonl.gz", "wt", encoding="utf-8") as stream:
        for number, defect in enumerate(COMPONENTS, 1):
            root = Path(work) / str(number)
            revision = _incident(root, defect)
            for layout, plan in plans.items():
                sources, evidence = _record(root / layout, revision, layout)
                scope = {"repository": "local/probe-study", "sha": revision.sha, "run": number,
                         "attempt": LAYOUTS.index(layout) + 1}
                edges = [list(pair) for pair in itertools.pairwise(COMPONENTS)] if layout == "cumulative" else []
                for index, order in enumerate(itertools.permutations(COMPONENTS), 1):
                    spec = {"version": 1, "scope": scope, "order": edges, "transfers": [],
                            "sources": {c: sources[c] for c in order}}
                    graph = IncidentGraph(spec, revision, evidence)
                    for limit, policy in itertools.product(LIMITS, POLICIES):
                        report = _trial(revision, evidence, graph, plan, policy, limit)
                        diagnosis = report["diagnosis"] or {}
                        location = diagnosis.get("location")
                        confirmed = bool(report["status"] == "diagnosis_only" and location and diagnosis.get("evidence"))
                        trace = [step["fact"]["source"] for step in report["trace"]]
                        row = {"scenario": number, "sha": revision.sha, "defect": defect, "layout": layout,
                               "order_id": index, "registry": " ".join(order), "limit": limit, "policy": policy,
                               "status": report["status"], "location": location, "confirmed": confirmed,
                               "correct": confirmed and location == defect, "probes": len(trace), "path": " ".join(trace),
                               "trace_line": len(rows) + 1}
                        stream.write(json.dumps(report, separators=(",", ":")) + "\n")
                        rows.append(row)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = _summarize(rows)
    write_json(out / "summary.json", summary)
    (out / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.out), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
