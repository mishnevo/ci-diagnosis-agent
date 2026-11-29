"""Evaluator for three workflows with the same visible error. Labels stay outside the investigator."""

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

from ci_agent.actions_transfer import investigate_run
from ci_agent.investigation import Budget
from ci_agent.observations import read_json, write_json
from ci_agent.transfer import run_local_transfer


TEMPLATE = Path(__file__).resolve().parents[1] / "examples" / "transfer"
CASES = {"a": ("build_name", "not_built"), "b": ("publish_name", "not_published"), "c": ("consume_name", "stale_name")}


def prepare(slot, dest):
    shutil.copytree(TEMPLATE, dest)
    cfg = read_json(dest / "ci.json")
    cfg[CASES[slot][0]] = "service-1.0.jar"
    write_json(dest / "ci.json", cfg)


def audit(out):
    out.mkdir(parents=True)
    repo, run, attempt = os.environ["GITHUB_REPOSITORY"], int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"])
    rows = []
    for slot, (_, gold) in CASES.items():
        with tempfile.TemporaryDirectory(prefix="ci-handoff-case-") as tmp:
            sample = Path(tmp) / "project"
            prepare(slot, sample)
            local = run_local_transfer(sample, Budget())
            write_json(out / f"{slot}-local.json", local)
        for policy in ("adaptive", "fixed"):
            # GitHub may still be finalizing a completed job's log blob.
            for poll in range(4):
                report = investigate_run(repo, run, attempt, f"Build {slot}", f"Consume {slot}",
                                         f"handoff-{slot}-{run}-{attempt}", "service-2.0.jar", Budget(), policy)
                if "GitHub HTTP 404" not in str(report) or poll == 3:
                    break
                time.sleep(4)
            write_json(out / f"{slot}-{policy}.json", report)
            actual = (report.get("diagnosis") or {}).get("key")
            match = (gold == actual and report["status"] == "confirmed" and report["context"].get("sha") == os.environ["GITHUB_SHA"]
                     and local["status"] == "verified_repair" and local["rounds"][0]["investigation"]["diagnosis"]["key"] == gold)
            probes = [e["probe"] for e in report.get("trace", []) if "probe" in e]
            row = {"slot": slot, "expected": gold, "diagnosis": actual, "policy": policy, "checks": probes,
                   "match": match, "api_calls": report["usage"]["api_calls"], "local_verification": local["status"]}
            rows.append(row)
            print(slot, policy, actual, probes, "OK" if match else report.get("reason", report["status"]), flush=True)
    write_json(out / "summary.json", {"repository": repo, "run": run, "attempt": attempt, "sha": os.environ["GITHUB_SHA"], "rows": rows})
    return int(not all(row["match"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    case = sub.add_parser("prepare")
    case.add_argument("slot", choices=CASES)
    case.add_argument("directory", type=Path)
    measure = sub.add_parser("audit")
    measure.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.slot, args.directory)
    else:
        raise SystemExit(audit(args.directory))
