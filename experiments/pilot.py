"""Execute the labelled development cases and score only after the agent has returned."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ci_agent.observations import read_json, write_json
from ci_agent.trials import hashes, run_trial
from .fixtures import ROOT, prepare


CASES = read_json(Path(__file__).with_name("cases.json"))


def location(decision):
    action = decision["action"]
    if "key" in action:
        return f"{action['file']}#{action['key']}"
    if "line" in action:
        return f"{action['file']}:{action['line']}"
    return action.get("component")


def evaluate(case, result, unchanged):
    diagnosis, check = result["decision"], result["verification"]
    observed = {"exit": result["original_exit"], "category": diagnosis["category"], "outcome": diagnosis["outcome"],
                "location": location(diagnosis), "confirmed": check["confirmed"] if check else None,
                "followup": check["candidate_outcome"] if check else None}
    criteria = {field: value == observed[field] for field, value in case["expected"].items()}
    criteria["fixture_unchanged"] = unchanged
    if diagnosis["outcome"] == "clarify_requirement":
        criteria["question_present"] = bool(diagnosis["action"].get("question"))
    return {"id": case["id"], "kind": case["kind"], "profile": case["profile"], "expected": case["expected"],
            "observed": observed, "criteria": criteria, "match": all(criteria.values()),
            "seconds": result["seconds"], "original_seconds": result["original_seconds"],
            "verification_seconds": check["seconds"] if check else None, "reruns": int(check is not None)}


def run_case(case, out):
    with tempfile.TemporaryDirectory(prefix="ci-specimen-") as scratch:
        project = Path(scratch) / "project"
        statuses = prepare(case, project)
        before = hashes(case["profile"], project)
        result = run_trial(case["profile"], project, out, status_sequence=statuses)
        row = evaluate(case, result, before == hashes(case["profile"], project))
    write_json(out / "evaluation.json", row)
    return row


def summary(report):
    rows = report["cases"]
    lines = ["## Пилот диагностики CI", "",
             "| Случай | Группа | Исходный код выхода | Категория и действие | Повторная проверка | Совпадение с разметкой |",
             "| --- | --- | ---: | --- | --- | --- |"]
    names = {"incident": "одиночный", "compound": "составной", "control": "контроль"}
    for row in rows:
        obs = row.get("observed", {})
        confirmed = obs.get("confirmed")
        verdict = "прошла" if confirmed is True else ("отклонена" if confirmed is False else "—")
        followup = f" ({obs['followup']})" if confirmed is False else ""
        lines.append(f"| {row['id']} | {names[row['kind']]} | {obs.get('exit', '—')} | "
                     f"{obs.get('category') or '—'} / {obs.get('outcome', 'ошибка стенда')} | "
                     f"{verdict}{followup} | {'да' if row['match'] else 'нет'} |")
    lines += ["", f"С разметкой совпало {sum(r['match'] for r in rows)} из {len(rows)} прогонов. "
              f"Результаты каждой группы приведены отдельно в summary.json. Время серии — {report['seconds']} с.",
              "Для запуска использовались фиксированные правила. Вызовов языковой модели — 0.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[r["id"] for r in CASES], action="append", dest="cases")
    parser.add_argument("--out", type=Path, help="new or empty output directory")
    args = parser.parse_args()
    if args.out is None:
        base = Path("results")
        base.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="series-", dir=base))
    else:
        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            parser.error("--out must be new or empty to keep each run's evidence separate")
    start = time.monotonic()
    rows = []
    for case in CASES:
        if args.cases and case["id"] not in args.cases:
            continue
        dest = out / case["id"]
        try:
            row = run_case(case, dest)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            dest.mkdir(parents=True, exist_ok=True)
            row = {"id": case["id"], "kind": case["kind"], "profile": case["profile"], "match": False,
                   "expected": case["expected"], "error": f"{type(exc).__name__}: {exc}"}
            write_json(dest / "evaluation.json", row)
        rows.append(row)
        print(f"{case['id']}: {'OK' if row['match'] else 'MISMATCH'}", flush=True)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    state = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True, capture_output=True)
    report = {"revision": os.environ.get("GITHUB_SHA") or revision.stdout.strip() or None,
              "worktree_dirty": bool(state.stdout) if state.returncode == 0 else None,
              "run_id": os.environ.get("GITHUB_RUN_ID"), "attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
              "method": "fixed-rules", "model_calls": 0, "seconds": round(time.monotonic() - start, 3),
              "groups": {kind: {"count": len(group), "matched": sum(r["match"] for r in group)}
                         for kind in ("incident", "compound", "control") if (group := [r for r in rows if r["kind"] == kind])},
              "cases": rows}
    write_json(out / "summary.json", report)
    (out / "summary.md").write_text(summary(report), encoding="utf-8")
    print(out.resolve())
    return 0 if all(r["match"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
