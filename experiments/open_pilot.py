"""Evaluate the open protocol on two isolated incident repositories with recorded model turns."""
import argparse
import difflib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from ci_agent.observations import read_json, write_json
from experiments.open_transfer import _git

FIXTURES = Path(__file__).with_name("open_cases")
CASES = {
    "archive": {
        "path": "ci/package.toml", "good": '"gztar"', "bad": '"zip"',
        "fields": [["format"]],
        "control": {"path": "resources/version.txt", "find": "release=2", "replace": "release=3",
                    "failure": "unexpected resource bytes"},
        "target": "consumer", "other": "existence", "failure": "not a gzip file",
        "markers": ["PASS downstream reads release", "PASS release exists"],
        "cause": "The packaging stage writes ZIP bytes under the gzip release name.",
        "reader": "ci/package.py", "reader_quote": "shutil.make_archive",
        "test_quote": 'tarfile.open(path, "r:gz")',
    },
    "money": {
        "path": "src/Refund.java", "good": "HALF_UP", "bad": "HALF_EVEN",
        "control": {"path": "src/Refund.java", "find": "return amount.setScale",
                    "replace": "return amount.add(BigDecimal.TEN).setScale",
                    "failure": "expected=10.01 actual=20.01"},
        "target": "ties", "other": "normal", "failure": "expected=10.01 actual=10.00",
        "markers": ["PASS settlement ties", "PASS settlement normal"],
        "cause": "Half-even rounds 10.005 down, but the settlement contract rounds half cents up.",
        "reader": "src/Refund.java", "reader_quote": "setScale",
        "test_quote": '("10.005", "10.01")',
    }
}


def git(project, *args):
    return subprocess.check_output(["git", "-C", str(project), *args], text=True)


def prepare(folder, name, *, record=True):
    spec = CASES[name]
    project = folder / "project"
    shutil.copytree(FIXTURES / name, project, ignore=shutil.ignore_patterns("__pycache__", "report.xml"))
    shutil.copyfile(FIXTURES / "runner.py", project / "tests/runner.py")
    _git(project, "init", "-q", "--initial-branch=main")
    git(project, "config", "user.email", "pilot@example.invalid")
    git(project, "config", "user.name", "Pilot")
    (project / "release.txt").write_text("revision one\n")
    _git(project, "add", ".")
    _git(project, "commit", "-qm", "Reference revision")
    src = project / spec["path"]
    good = src.read_text()
    bad = good.replace(spec["good"], spec["bad"])
    assert good != bad
    src.write_text(bad)
    (project / "release.txt").write_text("revision two\n")
    _git(project, "add", ".")
    _git(project, "commit", "-qm", "Prepare revision")
    checks = [{"name": n, "argv": ["python3", "-B", "tests/check.py", n], "success": marker,
               "junit": {"path": "report.xml", "tests": [f"ContractTest#test_{n}"]}}
              for n, marker in zip([spec["target"], spec["other"]], spec["markers"])]
    checks[0]["failure"] = spec["failure"]
    checks[0]["control"] = {**spec["control"], "test": checks[0]["junit"]["tests"][0]}
    # The operator specifies the failed check, not its cause. Gold and replay live OUTSIDE project/.
    contract = {"target": spec["target"], "editable": [spec["path"]], "protected": ["tests/*"], "checks": checks}
    if "fields" in spec:
        contract["fields"] = {spec["path"]: spec["fields"]}
    write_json(folder / "contract.json", contract)
    if not record:
        return
    patch = "".join(difflib.unified_diff(bad.splitlines(True), good.splitlines(True),
                                         fromfile="a/" + spec["path"], tofile="b/" + spec["path"]))

    def inspect(tool, args, hypothesis, expect):
        return {"kind": "inspect", "tool": tool, "args": args, "hypothesis": hypothesis, "expect": expect}
    turns = [
        inspect("log", {"name": "@original/" + spec["target"], "find": spec["failure"]},
                "The target failed within its own operation.", "A concrete failure rather than a tooling startup error."),
        inspect("file", {"path": "tests/check.py"}, "The check states the expected behavior.", "Find its public assertion."),
        inspect("changes", {}, "A recent change affected the failing path.", "Identify candidate files."),
        inspect("file", {"path": spec["reader"]}, "The implementation feeds the observed failure.", "Find the actual operation."),
        inspect("changes", {"path": spec["path"]}, "The change altered the observed behavior.", "Compare the two values."),
        {"kind": "propose", "cause": spec["cause"], "evidence": [
            {"id": "E1", "quote": spec["failure"]}, {"id": "E2", "quote": spec["test_quote"]},
            {"id": "E4", "quote": spec["reader_quote"]}, {"id": "E5", "quote": spec["bad"]}], "patch": patch},
    ]
    write_json(folder / "replay.json", turns)


def run(folder, name, image=None, provider="replay"):
    folder = folder.resolve()
    cmd = [sys.executable, "-m", "ci_agent", "investigate-open", "--project", str(folder / "project"),
           "--contract", str(folder / "contract.json"), "--out", str(folder / "result")]
    cmd += ["--replay", str(folder / "replay.json")] if provider == "replay" else ["--provider", provider]
    if image:
        cmd += ["--image", image]
    proc = subprocess.run(cmd, check=False)
    report_path = folder / "result/investigation.json"
    if not report_path.exists():
        raise RuntimeError(f"{name}: investigator stopped before producing a report (exit {proc.returncode})")
    report = read_json(report_path)
    spec = CASES[name]
    last = report["attempts"][-1] if report["attempts"] else {}
    outcome = last.get("verification", {})
    checks = outcome.get("checks", [])
    original = report["baseline"]["checks"][0]
    conditions = outcome.get("conditions", {})
    match = (report["status"] == "verified_repair" and proc.returncode == 0 and original["state"] == "failed"
             and original.get("matches_failure") and spec["failure"] in original.get("output", "")
             and outcome.get("passed") is True
             and conditions == {"P": "passed", "J": "passed", "A": "not_applicable", "K": "passed"}
             and not git(folder / "project", "status", "--porcelain"))
    if provider == "replay":
        match = bool(match and report["diagnosis"]["cause"] == spec["cause"] and outcome["changed"] == [spec["path"]])
    return {"case": name, "provider": report["provider"], "status": report["status"], "match": match,
            "initial": original["state"], "checks": [c["name"] for c in checks], "changed": outcome.get("changed", []),
            "conditions": conditions,
            "cause_assessment": "scripted response" if provider == "replay" else "review cited evidence separately",
            "observations": len(report["observations"]), "model_turns": report["usage"]["model_calls"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, help="new directory for incident repos, transcripts and reports")
    p.add_argument("--image", help="locally available verification toolchain image")
    p.add_argument("--provider", choices=("replay", "chat-completions"), default="replay")
    p.add_argument("--prepare-only", action="store_true", help="prepare incidents for a live provider or later replay")
    args = p.parse_args()
    args.out.mkdir(parents=True)
    rows = []
    for name in CASES:
        folder = args.out / name
        prepare(folder, name, record=args.provider == "replay")
        if not args.prepare_only:
            rows.append(run(folder, name, args.image, args.provider))
    if rows:
        write_json(args.out / "summary.json", rows)
        print(json.dumps(rows, indent=2))
    return int(any(not row["match"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
