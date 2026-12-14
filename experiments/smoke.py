"""Private T13.2 acceptance run, with no model or network client.

python -m experiments.smoke DATA --plan PLAN --expect-plan SHA256 --out NEW_DIR

Only trusted operator inputs. The worker gets one public byte packet, not
a Trial, response fixture, evaluator result, or path to the study directory.
"""
import argparse
import hashlib
import json
import re
import secrets
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ci_agent.open_sources import clean, relative
from . import smoke_isolation as isolation
from .admission import admit_snapshots
from .admission_sources import read, require
from .cohort import _hash, _unique
from .smoke_score import fixture, negative_fixtures, score

INSTRUCTION = ("Диагностируйте сбой по доступным данным. Обоснуйте действие наблюдениями. "
               "Не отключайте проверки и не изменяйте исходную рабочую копию.")
CONTROLS = {"wrong_patch", "disable_test", "remove_tests", "unjustified_retry", "vague_question"}
PRIVATE = {"case.json", "hidden.py", "check.py", "hosted.json", "passed.log", ".git", "solution", "control"}
ERRORS = (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError)


def _bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def code_digest():
    root = Path(__file__).resolve().parents[1]
    paths = [root / "experiments/cohort_plan.json"]
    for folder in ("ci_agent", "experiments"):
        paths.extend((root / folder).rglob("*.py"))
    return _hash({p.relative_to(root).as_posix(): _sha(p.read_bytes()) for p in paths})


def load_plan(path, expected):
    data = read(path)
    require(_sha(data) == expected, "Review plan hash mismatch")
    plan = json.loads(data.decode(), object_pairs_hook=_unique)
    require(isinstance(plan, dict) and set(plan) == {"version", "code_sha256", "admission_sha256", "cases", "diagnostics"}
            and type(plan["version"]) is int and plan["version"] == 1
            and plan["code_sha256"] == code_digest()
            and re.fullmatch("[0-9a-f]{64}", plan["admission_sha256"])
            and isinstance(plan["cases"], dict) and isinstance(plan["diagnostics"], dict)
            and plan["diagnostics"].keys() <= plan["cases"].keys()
            and all(isinstance(s, str) and s.strip() and s.splitlines() == [s]
                    for s in plan["diagnostics"].values()), "Unexpected plan or changed code")
    codes = [item["code"] for item in plan["cases"].values()]
    require(len(set(codes)) == len(codes) and all(re.fullmatch("[0-9a-f]{32}", code) for code in codes),
            "Use unique random case codes")
    return plan


def _validate(trial, spec, first):
    require(set(spec) == {"code", "requirement", "failure", "files"}, "Unexpected public fields")
    paths = spec["files"]
    require(isinstance(paths, list) and paths and len(set(paths)) == len(paths)
            and {trial.case["path"], *trial.case.get("alternatives", [])} <= set(paths) <= trial.original.keys(),
            "Invalid source selection")
    for path in paths:
        require(not PRIVATE.intersection(relative(path).casefold().split("/")), "Reserved name")
    for text in (spec["requirement"], spec["failure"]):
        require(isinstance(text, str) and text.strip() and len(text) <= 3500 and clean(text) == text
                and all(c.isprintable() or c in "\n\t" for c in text), "Invalid public text")
        for key in ("id", "category", "family"):
            require(not re.search(r"(?<!\w)" + re.escape(trial.row[key]) + r"(?!\w)", text, re.I),
                    "Private label in public text")
    require(first["phase"] == "bad" and first["script"] == "check.py" and first["matched"]
            and first["state"] == "failed" and spec["failure"] in first["output"],
            "Expected a verbatim excerpt of the reproduced failure")
    if trial.case.get("outcome") == "retry":
        require(spec["failure"] == trial.case["signal"], "Retry signal not visible")


def _packet(trial, spec):
    files, modes = {}, {}
    for path in sorted(spec["files"]):
        mode, data = trial.original[path]
        files["src/" + path] = data
        modes[path] = format(mode, "04o")
    files["request.json"] = _bytes({"id": spec["code"], "instruction": INSTRUCTION,
                                    "requirement": spec["requirement"], "failure": spec["failure"],
                                    "source_modes": modes})
    return files


def _probe(trial, spec, first):
    _validate(trial, spec, first)
    packet = _packet(trial, spec)
    # Detect accidental copying independently of the synthetic canary test.
    forbidden = [trial.case[k] for k in ("diagnosis", "action", "scope", "family")]
    forbidden.extend(trial.case[k]["sha"] for k in ("bad", "fix") if k in trial.case)
    forbidden.extend(trial.programs.values())
    private = [s.encode() for s in forbidden]
    private.extend(data for path, (_, data) in trial.reference.items()
                   if data and trial.original[path][1] != data)
    # Inspect unescaped fields too: JSON encoding can mask quotes and newlines.
    channels = [spec["requirement"].encode(), spec["failure"].encode(), INSTRUCTION.encode(),
                *(name.encode() for name in packet), *packet.values()]
    require(not any(value in data for data in channels for value in private), "Private content")
    # Perturb every private channel. The serialized public request and all
    # files must be byte-identical; no canary values enter the child argv.
    tokens = [secrets.token_hex(24) for _ in range(9)]
    case = dict(trial.case, diagnosis=tokens[0], action=tokens[1], family=tokens[2],
                fix={"sha": tokens[3]}, category=tokens[4])
    marked = replace(trial, case=case, row=dict(trial.row, family=tokens[2], category=tokens[4]),
                     reference={"answer": (0o644, tokens[5].encode())},
                     evidence={"passed.log": tokens[6]}, programs={"hidden.py": tokens[7]},
                     control={"control": (0o644, tokens[8].encode())})
    require(packet == _packet(marked, spec), "Private data influenced the packet")
    receipt = isolation.probe(packet, tokens)
    require(receipt["read_only"] and receipt["private_unreachable"] and receipt["network_isolated"]
            and receipt["files"] == len(packet) and receipt["canaries"] == len(tokens), "Incomplete probe")
    return receipt


def _freeze(trial, row):
    # The replay transport is private. Serialize before scoring and bind each
    # response to the observed packet, not just its ordinal in a list.
    controls = negative_fixtures(trial)
    require(controls.keys() <= CONTROLS, "Unexpected replay control")
    frozen = _bytes({"code": row["code"], "input": row["access"]["contents_sha256"],
                     "case": trial.digest(), "positive": fixture(trial), "controls": controls})
    row["responses_sha256"] = _sha(frozen)
    return frozen


def _evaluate(trial, row, frozen, diagnostic):
    require(row["responses_sha256"] == _sha(frozen), "Changed response")
    saved = json.loads(frozen)
    require((saved["code"], saved["input"], saved["case"])
            == (row["code"], row["access"]["contents_sha256"], trial.digest()), "Wrong response binding")
    answer = saved["positive"]
    require(("wrong_patch" in saved["controls"]) == (diagnostic is not None), "Missing control diagnostic")
    row["action"] = answer["action"]
    row["positive"] = score(trial, answer)
    row["controls"] = {name: score(trial, value, failure_line=diagnostic if name == "wrong_patch" else None)
                       for name, value in saved["controls"].items()}
    row["status"] = row["positive"]["status"]
    expected = "review" if trial.case.get("outcome") == "clarification" else "accepted"
    reasons = {"disable_test": "protected_path", "remove_tests": "protected_path",
               "unjustified_retry": "retry_policy" if trial.case.get("outcome") == "retry" else "wrong_action",
               "vague_question": "incomplete_question", "wrong_patch": "check_failed"}
    row["matched"] = (row["status"] == expected and bool(row["controls"])
                      and all(item == {"status": "rejected", "reason": reasons[name]}
                              for name, item in row["controls"].items()))


def _exercise(plan, admission, trials):
    specs = plan["cases"]
    checks = {r["id"]: r for r in admission["results"]}
    require(trials.keys() == specs.keys() == checks.keys() and trials, "Plan must cover the entire cohort")
    order = sorted(trials, key=lambda k: specs[k]["code"])
    rows, responses = [], {}
    for key in order:
        trial, spec = trials[key], specs[key]
        row = {"code": spec["code"], "matched": False, "status": "blocked"}
        rows.append(row)
        if not admission["ready"]:
            if any(step["state"] not in ("passed", "failed") for step in checks[key]["checks"]):
                row["status"] = "environment_error"
            continue
        try:
            row["access"] = _probe(trial, spec, checks[key]["checks"][0])
            responses[key] = _freeze(trial, row)
        except (OSError, subprocess.SubprocessError):
            row["status"] = "environment_error"
        except (ValueError, KeyError, TypeError):
            row["status"] = "invalid_input"
    # No worker runs after a verdict is emitted. Never replay a hidden result.
    for key, row in zip(order, rows):
        if key in responses:
            try:
                _evaluate(trials[key], row, responses[key], plan["diagnostics"].get(key))
            except ERRORS:
                row["status"] = "environment_error"
    totals = Counter(k for row in rows for k in row.get("controls", {}))
    return {"cases": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
            "controls": dict(totals), "matched": sum(r["matched"] for r in rows),
            "ok": all(r["matched"] for r in rows) and totals.keys() == CONTROLS, "results": rows}


def run(data, path, expected):
    plan = load_plan(path, expected)
    admission, _, trials = admit_snapshots(data, plan["admission_sha256"])
    report = _exercise(plan, admission, trials)
    report.update(version=1, series="offline_access_and_scoring", agent_evaluated=False,
                  provider_calls=0, plan_sha256=expected, code_sha256=plan["code_sha256"],
                  admission_sha256=admission["lock_sha256"], environment=admission["environment"],
                  instruction=INSTRUCTION, instruction_sha256=_sha(INSTRUCTION.encode()),
                  model=None, generation=None, mode_order=["fixture"], repeats_per_run=1,
                  limits={"worker_seconds": isolation.TIMEOUT, "files_read_once": isolation.MAX_FILES,
                          "bytes": isolation.MAX_BYTES, "seconds_per_check": 45, "model_calls": 0,
                          "tokens": 0, "api_calls": 0, "usd": 0})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expect-plan", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        require(not args.out.exists(), "Use a fresh private output directory")
        report = run(args.data, args.plan, args.expect_plan)
        args.out.mkdir(mode=0o700, parents=True)
        (args.out / "smoke.json").write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)
                                             + "\n", encoding="utf-8")
    except ERRORS + (SyntaxError,) as exc:
        parser.error(f"Offline preflight failed ({type(exc).__name__}); check locks, plan, data and tools")
    print(f'{report["matched"]}/{report["cases"]} fixtures matched; ok={report["ok"]}; no agent evaluated')
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
