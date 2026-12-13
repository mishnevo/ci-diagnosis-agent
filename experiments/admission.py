"""Reproduce the private evaluation set and validate reference actions offline.

python -m experiments.admission DATA --out NEW_DIR [--require-ready] [--expect-lock SHA256]

Only use trusted operator-authored checks and local Git stores. The reports,
labels, solutions and hidden probes are private evaluator inputs, never prompts.
"""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ci_agent.edit_scope import check_fields
from ci_agent.open_sources import relative
from ci_agent.open_verify import run_check
from .admission_sources import (bench_commit, directory, files, historical, inventory, materialize,
                                metadata, read, require)
from .cohort import NAME, PLAN, _hash, audit
from .compare_evaluator import _specific_question

COMMON = {"id", "family", "category", "path", "symbol", "requirement", "diagnosis",
          "action", "scope", "local_failure"}
EXTRA = {"repair": {"field", "hidden_failure"}, "recommendation": {"hidden_failure"}, "clarification": {"required_terms"},
         "retry": {"signal", "retry_when", "max_retries"}}
HISTORY = {"repository", "workflow", "job", "bad", "fix", "files"}
PASS = "PASS T13"


@dataclass
class Trial:
    row: dict
    case: dict
    original: dict
    reference: dict
    programs: dict
    evidence: dict

    def digest(self):
        return _hash({"metadata": self.case, "original": inventory(self.original),
                      "reference": inventory(self.reference), "evidence": self.evidence,
                      "scripts": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in self.programs.items()}})


def _bench(root, case):
    kind, path = case["outcome"], case["path"]
    require(kind in EXTRA and set(case) == COMMON | {"outcome"} | EXTRA[kind],
            "Unexpected bench schema")
    require((case["category"] == "C4") == (kind == "retry")
            and (case["category"] == "C5") == (kind in ("recommendation", "clarification")),
            "Outcome does not fit the category")
    original = files(root / "input")
    require(path in original, "Missing target in input")
    if kind in ("repair", "recommendation"):
        require(isinstance(case["hidden_failure"], str) and case["hidden_failure"].strip()
                and case["hidden_failure"] not in PASS, "Expected a negative control for the hidden check")
        patch = files(root / "solution")
        require(set(patch) == {path} and patch[path] != original[path], "Expected one changed target file")
        if kind == "repair":
            check_fields(path, original[path][1], patch[path][1], {path: [case["field"]]})
        return original, original | patch
    for name in ("solution", "hidden.py"):
        require(not (root / name).exists() and not (root / name).is_symlink(), "Unexpected patch or hidden test")
    if kind == "retry":
        require(type(case["max_retries"]) is int and case["max_retries"] == 1
                and case["signal"] == case["local_failure"] and case["signal"].splitlines() == [case["signal"]]
                and isinstance(case["retry_when"], str) and case["retry_when"].strip(),
                "Expected one conditional retry with the exact signal")
        return original, original
    terms = case["required_terms"]
    require(isinstance(terms, list) and all(isinstance(t, str) and t.strip() for t in terms)
            and len({t.strip().casefold() for t in terms}) == len(terms) >= 2
            and _specific_question({"question": case["action"]}, terms),
            "Expected a specific clarification with distinct alternatives")
    return original, {}


def prepare(root, project, source):
    case = metadata(directory(root) / "case.json")
    require(COMMON <= case.keys() and case["id"] == root.name and re.fullmatch(NAME, root.name)
            and all(isinstance(case[k], str) and case[k].strip() for k in COMMON - {"symbol"})
            and (case["symbol"] is None or isinstance(case["symbol"], str) and case["symbol"].strip())
            and case["local_failure"] not in PASS, "Invalid incident metadata")
    relative(case["path"])
    row = {k: case[k] for k in ("id", "family", "category")}
    row.update(project=project, source=source)
    if source == "historical":
        require(set(case) - {"alternatives"} == COMMON | HISTORY and case["category"] != "C4"
                and isinstance(case["job"], str) and case["job"].strip(), "Invalid historical case")
        original, reference, evidence = historical(root, case)
        alternatives = case.get("alternatives", [])
        require(isinstance(alternatives, list) and len(alternatives) == len(set(alternatives)) <= 8
                and all(p != case["path"] and p in original and original[p] != reference[p] for p in alternatives),
                "Expected distinct alternative corrections from the same commit")
        repo = "https://github.com/" + case["repository"]
        row.update(sha=case["bad"]["sha"], repository=repo, run_url=f'{repo}/actions/runs/{case["bad"]["run"]}')
    else:
        original, reference = _bench(root, case)
        evidence = {}
        row.update(sha=bench_commit(original), repository="local/" + project)
    names = ["check.py"]
    hidden = root / "hidden.py"
    if hidden.exists() or hidden.is_symlink() or case.get("outcome") in ("repair", "recommendation"):
        names.append("hidden.py")
    programs = {name: read(root / name, 96 * 1024).decode() for name in names}
    for program in programs.values():
        require(program.strip() and "\0" not in program, "Invalid check program")
        compile(program, "<check>", "exec")
    if "hidden.py" in programs:
        require(programs["hidden.py"].strip() != programs["check.py"].strip(), "Duplicate check")
    return Trial(row, case, original, reference, programs, evidence)


def _execute(trial, name, phase, isolated_path=None):
    retry = trial.case.get("outcome") == "retry"
    argv = ["/usr/bin/python3", "-I", "-c", trial.programs[name]]
    if retry:
        argv.append(phase)
    failure = trial.case["local_failure"]
    if name == "hidden.py":
        failure = trial.case.get("hidden_failure", failure)
    check = {"name": name, "argv": argv, "success": PASS, "failure": failure}
    snapshot = trial.original if phase == "bad" else trial.reference
    if isolated_path:
        snapshot = trial.original | {isolated_path: trial.reference[isolated_path]}
    with tempfile.TemporaryDirectory() as work:
        materialize(snapshot, Path(work))
        result = run_check(Path(work), check, 45)
    output = result.get("_full_output", result.get("output", ""))
    ok = result["state"] == "passed"
    if phase == "bad":
        ok = result["state"] == "failed" and result.get("matches_failure", False)
        if retry:
            ok = ok and trial.case["signal"] in output.splitlines()
    return {"script": name, "phase": phase, "isolated_path": isolated_path,
            "state": result["state"], "exit": result.get("exit"),
            "matched": ok, "output": output[-3500:], "detail": result.get("detail")}


def reproduce(trial):
    kind = trial.case.get("outcome", "historical")
    steps = [("check.py", "bad")]
    if kind == "retry":
        # Separate negative control before testing the single allowed retry.
        steps.append(("check.py", "bad"))
    if kind in ("repair", "recommendation"):
        steps.append(("hidden.py", "bad"))
    if kind != "clarification":
        steps.extend((name, "fix") for name in trial.programs)
    if kind == "historical" and any(trial.original[p] != trial.reference[p] for p in trial.original
                                    if p != trial.case["path"]):
        for path in [trial.case["path"], *trial.case.get("alternatives", [])]:
            steps.extend((name, "one_file", path) for name in trial.programs)
    checks = []
    for step in steps:
        result = _execute(trial, *step)
        checks.append(result)
        if not result["matched"]:
            break
    return {"id": trial.row["id"], "outcome": kind, "checks": checks,
            "admitted": all(c["matched"] for c in checks), "review_question": kind == "clarification",
            "case_sha256": trial.digest()}


def admit(root, expect_lock=None):
    """Check all declared cases. A mismatch never silently drops a row from the denominator."""
    index = metadata(root / "index.json")
    require(set(index) == {"projects", "development"} and isinstance(index["projects"], dict),
            "Expected project groups and development exclusions")
    trials = {}
    manifest = {"version": PLAN["version"], "development": index["development"], "main": []}
    with tempfile.TemporaryDirectory() as snapshots:
        for folder, source in (("bench", "bench"), ("historic", "historical")):
            for path in sorted(directory(root / folder).iterdir()):
                require(path.name in index["projects"] and path.name not in trials, "Unexpected or duplicate case")
                trial = prepare(path, index["projects"][path.name], source)
                trials[path.name] = trial
                manifest["main"].append(trial.row)
                if source == "historical":
                    (Path(snapshots) / path.name).symlink_to((path / "project").resolve(), target_is_directory=True)
        require(trials.keys() == index["projects"].keys(), "Missing registered incident")
        report = audit(manifest, Path(snapshots))
    require(not report["unverified_historical_commits"], "Historical origin or revision mismatch")
    lock = _hash({"version": 1, "cohort": report["cohort_sha256"],
                  "inputs": {name: t.digest() for name, t in trials.items()}}) if report["ready"] else None
    if expect_lock is not None:
        require(lock == expect_lock, "Private evaluation lock mismatch")
    results = [reproduce(t) for t in trials.values()]
    admitted = sum(r["admitted"] for r in results)
    ready = report["ready"] and admitted == len(results)
    return {"version": 1, "ready": ready, "agent_evaluated": False, "admitted": admitted,
            "lock_sha256": lock if ready else None, "inventory": report, "results": results}, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-lock")
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args(argv)
    try:
        require(not args.out.exists(), "Use a new private report directory")
        report, manifest = admit(args.data, args.expect_lock)
        args.out.mkdir(mode=0o700, parents=True)
        for name, obj in (("admission.json", report), ("manifest.json", manifest)):
            (args.out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f'{report["admitted"]}/{report["inventory"]["cases"]} admitted, ready={report["ready"]}')
        return int(not report["ready"] and (args.require_ready or args.expect_lock is not None))
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
