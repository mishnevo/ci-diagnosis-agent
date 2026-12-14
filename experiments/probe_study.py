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


def _batches(layout):
    batches = {component: (component,) if layout == "independent" else COMPONENTS[:i + 1]
               for i, component in enumerate(COMPONENTS)}
    if layout == "cross":
        # A useful split which is not a direct witness of the failure boundary.
        batches["cross"] = ("core", "web")
    return batches


def _record(folder, revision, layout):
    folder.mkdir()
    release = json.loads(revision.file("release.json"))
    sources = {}
    for stage, batch in _batches(layout).items():
        data = _test(release, batch)
        path = folder / f"{stage}.xml"
        path.write_bytes(data)
        sources[stage] = {"kind": "junit", "tests": [TEST], "name": path.name,
                          "sha256": hashlib.sha256(data).hexdigest(), "seconds": 1}
    return sources, Evidence(sorted(folder.glob("*.xml")))


def _plan(layout):
    """Predict all single defects before reading any reports. Do not label the incident."""
    batches = _batches(layout)
    probes = [{"id": c, "op": "passed", "source": c, "item": TEST} for c in batches]
    hypotheses = []
    for i, component in enumerate(COMPONENTS):
        # For cumulative checks require both sides of the first failure boundary.
        required = [component]
        if layout != "independent" and i:
            required.append(COMPONENTS[i - 1])
        hypotheses.append({"id": f"h{i}", "cause": f"Stale release version in {component}.",
                           "location": component, "required": required,
                           "predictions": {c: ["no" if component in batch else "yes"] for c, batch in batches.items()}})
    return {"kind": "plan", "version": 1, "probes": probes, "hypotheses": hypotheses}


def _trial(revision, evidence, graph, plan, policy, limit):
    report = investigate(revision, evidence, Adviser(Replay([plan])),
                         Budget(max_probes=limit, max_model_calls=1, max_tokens=32000),
                         symptom="Release version check failed", policy=policy, graph=graph)
    # The synthetic oracle knows there is one stale component. Evaluate
    # selector localisation, not the investigator's ability to prove a cause.
    matches = report.get("matched_hypotheses", [])
    valid_match = (len(matches) == 1 and matches[0].get("cause_verified") is False
                   and matches[0].get("location") in COMPONENTS and bool(matches[0].get("evidence")))
    if (report["diagnosis"] is not None or (matches and not valid_match)
            or report["status"] != ("insufficient_evidence" if valid_match else "budget_exhausted")
            or check(report) != report["usage"]["probes"] or len(report["plans"]) != 1
            or any(step["fact"]["value"] is None for step in report["trace"])):
        raise ValueError("Plan, evidence or trace is invalid")
    return report


def _paired(indexed, left, right):
    # Compare lengths only when both policies reached the right conclusion.
    pairs = [(value, indexed[right][key]) for key, value in indexed[left].items()]
    both = [(a, b) for a, b in pairs if a["correct"] and b["correct"]]
    return {
        "both_correct": len(both),
        f"only_{left}_correct": sum(a["correct"] and not b["correct"] for a, b in pairs),
        f"only_{right}_correct": sum(b["correct"] and not a["correct"] for a, b in pairs),
        "neither_correct": sum(not a["correct"] and not b["correct"] for a, b in pairs),
        f"{right}_shorter_if_both_correct": sum(b["probes"] < a["probes"] for a, b in both),
        f"{right}_longer_if_both_correct": sum(b["probes"] > a["probes"] for a, b in both),
        "same_length_if_both_correct": sum(a["probes"] == b["probes"] for a, b in both),
    }


def _summarize(rows, layouts=LAYOUTS, strategies=POLICIES):
    summary = {"series": "synthetic_control", "provider": "replay", "phase": "selector_localization",
               "family": "release_version_drift", "scenarios": len(COMPONENTS), "runs": len(rows),
               "orders_per_scenario": math.factorial(len(COMPONENTS)),
               "equal_probe_costs": True, "layouts": {}, "paired": {}}
    if "reserve" in strategies:
        summary.update(series="synthetic_reserve", reserve_vs_adaptive={},
                       orders_per_scenario={k: math.factorial(len(_batches(k))) for k in layouts})
    for layout, limit in itertools.product(layouts, LIMITS):
        group = [row for row in rows if row["layout"] == layout and row["limit"] == limit]
        policies, indexed = {}, {}
        for policy in strategies:
            trials = [row for row in group if row["policy"] == policy]
            indexed[policy] = {(r["scenario"], r["order_id"]): r for r in trials}
            policies[policy] = {"runs": len(trials), "matched": sum(r["matched"] for r in trials),
                                "correct": sum(r["correct"] for r in trials),
                                "exhausted": sum(r["status"] == "budget_exhausted" for r in trials),
                                "correct_by_defect": {c: sum(r["correct"] for r in trials if r["defect"] == c)
                                                      for c in COMPONENTS},
                                "mean_probes_by_defect": {c: fmean(r["probes"] for r in trials if r["defect"] == c)
                                                          for c in COMPONENTS},
                                "mean_probes": fmean(r["probes"] for r in trials)}
            if "reserve" in strategies:
                wrong = [r for r in trials if r["first_wrong"]]
                policies[policy].update(false_matches=sum(r["matched"] and not r["correct"] for r in trials),
                                        first_wrong_runs=len(wrong), first_wrong_correct=sum(r["correct"] for r in wrong))
        summary["layouts"].setdefault(layout, {})[str(limit)] = policies
        summary["paired"].setdefault(layout, {})[str(limit)] = _paired(indexed, "fixed", "adaptive")
        if "reserve" in strategies:
            summary["reserve_vs_adaptive"].setdefault(layout, {})[str(limit)] = _paired(indexed, "adaptive", "reserve")
    return summary


def _markdown(summary):
    orders = summary["orders_per_scenario"]
    lines = ["# Как порядок запросов влияет на локализацию сбоя", "",
             "Синтетическая проверка механизма выбора наблюдений. В четырёх ревизиях манифеста релиза "
             "поочерёдно устаревает один компонент. В каждой схеме все ревизии проверяются с одним "
             "заранее заданным планом Replay и равной стоимостью запросов. Качество модели и "
             "исправление кода здесь не оцениваются.", "",
             "Четыре позиции ошибки и 4! = 24 порядка регистрации дают 96 пар на каждый лимит и схему. "
             "Перестановки не увеличивают число дефектов. Успех означает, что единственная версия с совпавшими "
             "обязательными наблюдениями указывает верный компонент. Это не доказательство причины. Среднее число запросов при полном бюджете "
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
        lines.extend(["", f'При лимите 4 оба режима верно определили компонент в {pairs["both_correct"]} парах. '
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


def _reserve_markdown(summary):
    lines = ["# Резерв последнего чтения для локализации сбоя", "",
             "В режиме reserve последняя проверка получает приоритет, если её результат может дать "
             "недостающее прямое свидетельство и исключить остальные версии. Фактический результат "
             "проверяется так же, как в adaptive. До последнего шага выбор одинаков.", "",
             "У четырёх дефектов один план Replay на схему. Первая версия указывает на core и ошибается "
             "для трёх дефектов. При накопительных проверках нужны свидетельства по обе стороны границы "
             "сбоя или отказ первого теста. Перекрёстная схема добавляет к накопительным тестам общий "
             "отчёт по core и web. Он различает версии, но сам не подтверждает границу.", "",
             "Перебраны все 24 порядка четырёх отчётов и 120 порядков пяти. В строках приведены "
             "успехи среди всех запусков и отдельно при ошибочной первой версии. Чтения усреднены "
             "по всем запускам строки. Ложное совпадение означает выбор неверного компонента. Диагноз не устанавливается. "
             "Опыт с точными прогнозами и полными журналами не измеряет качество модели.", "",
             "| Схема | Лимит | Порядок | Успехи | При ошибочной первой версии | Ложные совпадения | Чтений |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    names = {"independent": "Независимая", "cumulative": "Накопительная", "cross": "Перекрёстная"}
    for layout, limits in summary["layouts"].items():
        for limit, policies in limits.items():
            for policy, stats in policies.items():
                mean = f'{stats["mean_probes"]:.4f}'.replace(".", ",")
                lines.append(f'| {names[layout]} | {limit} | {policy} | {stats["correct"]}/{stats["runs"]} | '
                             f'{stats["first_wrong_correct"]}/{stats["first_wrong_runs"]} | '
                             f'{stats["false_matches"]} | {mean} |')
    return "\n".join(lines) + "\n"


def run(out, *, reserve=False):
    out.mkdir(parents=True)
    rows = []
    layouts = (*LAYOUTS, "cross") if reserve else LAYOUTS
    strategies = (*POLICIES, "reserve") if reserve else POLICIES
    plans = {layout: _plan(layout) for layout in layouts}
    with tempfile.TemporaryDirectory() as work, gzip.open(out / "traces.jsonl.gz", "wt", encoding="utf-8") as stream:
        for number, defect in enumerate(COMPONENTS, 1):
            root = Path(work) / str(number)
            revision = _incident(root, defect)
            for attempt, (layout, plan) in enumerate(plans.items(), 1):
                sources, evidence = _record(root / layout, revision, layout)
                scope = {"repository": "local/probe-study", "sha": revision.sha, "run": number,
                         "attempt": attempt}
                edges = [list(pair) for pair in itertools.pairwise(COMPONENTS)] if layout != "independent" else []
                for index, order in enumerate(itertools.permutations(sources), 1):
                    spec = {"version": 1, "scope": scope, "order": edges, "transfers": [],
                            "sources": {c: sources[c] for c in order}}
                    graph = IncidentGraph(spec, revision, evidence)
                    for limit, policy in itertools.product(LIMITS, strategies):
                        report = _trial(revision, evidence, graph, plan, policy, limit)
                        matches = report.get("matched_hypotheses", [])
                        location = matches[0]["location"] if matches else None
                        matched = bool(matches)
                        trace = [step["fact"]["source"] for step in report["trace"]]
                        row = {"scenario": number, "sha": revision.sha, "defect": defect, "layout": layout,
                               "order_id": index, "registry": " ".join(order), "limit": limit, "policy": policy,
                               "status": report["status"], "location": location, "matched": matched,
                               "correct": matched and location == defect, "probes": len(trace), "path": " ".join(trace),
                               "trace_line": len(rows) + 1}
                        if reserve:
                            row["first_wrong"] = plan["hypotheses"][0]["location"] != defect
                        stream.write(json.dumps(report, separators=(",", ":")) + "\n")
                        rows.append(row)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = _summarize(rows, layouts, strategies)
    write_json(out / "summary.json", summary)
    markdown = _reserve_markdown if reserve else _markdown
    (out / "summary.md").write_text(markdown(summary), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--reserve", action="store_true", help="compare all three policies and include a cross-check")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.out, reserve=args.reserve), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
