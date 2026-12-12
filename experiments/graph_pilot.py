"""Compare graph policies via investigate-open on three local transfer incidents."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from .open_transfer import STAGES, SYMPTOM, prepare

REPLAY = Path(__file__).with_name("open_cases") / "transfer_plan.json"
LOG_SECONDS = {"produce": 2, "publish": 1, "receive": 3, "consume": 3}


def write_graph(folder: Path) -> Path:
    """Bind the public pipeline contract and attached logs to the incident revision."""
    revision = Revision(folder / "project")
    item = json.loads(revision.file("contract.json"))["artifact"]
    sources = {}
    for stage in STAGES:
        log = folder / "logs" / f"{stage}.log"
        sources[stage] = {"kind": "log", "name": log.name, "stage": stage,
                          "sha256": hashlib.sha256(log.read_bytes()).hexdigest(), "seconds": LOG_SECONDS[stage]}
    sources["ci.json"] = {"kind": "file", "path": "ci.json", "seconds": 0.3,
                          "settings": dict.fromkeys(("build_name", "publish_name", "consume_name"), item)}
    # Local incidents have no Actions run ID. Use a stable positive ID independent of the slot.
    scope = {"repository": "local/transfer", "sha": revision.sha, "run": int(revision.sha[:12], 16) + 1, "attempt": 1}
    path = folder / "graph.json"
    write_json(path, {"version": 1, "scope": scope, "sources": sources,
                      "order": list(zip(STAGES, STAGES[1:])),
                      "transfers": [["produce", "publish", item], ["publish", "receive", item]]})
    return path


def run(folder, policy, *, replay, provider):
    out = folder / policy
    cmd = [sys.executable, "-m", "ci_agent", "investigate-open", "--policy", policy,
           "--graph", str(folder / "graph.json"), "--project", str(folder / "project"),
           "--symptom", SYMPTOM, "--out", str(out)]
    for stage in STAGES:
        cmd += ["--log", str(folder / "logs" / f"{stage}.log")]
    cmd += ["--provider", provider] if provider else ["--replay", str(replay)]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, check=False)
    path = out / "investigation.json"
    report = read_json(path) if path.is_file() else {}
    return {"incident": folder.name, "policy": policy, "provider": provider or "replay",
            "exit_code": proc.returncode, "status": report.get("status", "cli_error"),
            "location": (report.get("diagnosis") or {}).get("location"),
            "probes": [step["probe"] for step in report.get("trace", [])], "usage": report.get("usage", {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for incidents and reports")
    parser.add_argument("--prepare-only", action="store_true", help="create incidents and graphs without a model")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replay", type=Path, default=REPLAY, help="plan responses shared by all runs")
    group.add_argument("--provider", choices=["chat-completions"], help="request a live plan separately for each run")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    rows = []
    for number, (slot, expected) in enumerate((("a", "produce"), ("b", "publish"), ("c", "consume")), 1):
        folder = args.out / f"{number:02d}"
        prepare(folder, slot)
        write_graph(folder)
        if args.prepare_only:
            continue
        for policy in ("adaptive", "fixed"):
            row = run(folder, policy, replay=args.replay, provider=args.provider)
            row["expected"] = expected
            row["match"] = row["exit_code"] == 0 and row["status"] == "diagnosis_only" and row["location"] == expected
            rows.append(row)
    if rows:
        write_json(args.out / "summary.json", rows)
        print(json.dumps(rows, indent=2))
    return int(any(not row["match"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
