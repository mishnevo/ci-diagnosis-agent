"""Compare policies on a single model plan and three independently generated incidents."""

import argparse
import json
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path

from ci_agent.adviser import Adviser, ChatCompletions
from ci_agent.investigation import Budget, Unavailable
from ci_agent.observations import read_json, write_json
from ci_agent.open_investigation import Replay
from ci_agent.open_plan import request_plan
from ci_agent.open_sources import Evidence, Revision
from ci_agent.selection import Fact, Probe, compare, confirmed, select
from ci_agent.transfer import item_fact
from .open_transfer import STAGES, SYMPTOM, prepare
from .transfer_cases import TEMPLATE

REPLAY = Path(__file__).with_name("open_cases") / "transfer_plan.json"


def catalogue(item):
    """Only public fixture capabilities and illustrative costs, no slot or diagnosis."""
    operations = {op: {"op": "contains", "source": op, "item": item} for op in STAGES[:3]}
    costs = {"produce": 2, "publish": 1, "receive": 3}
    for path in ("build_name", "publish_name", "consume_name"):
        operations[path] = {"op": "equals", "source": "ci.json", "path": path, "item": item}
        costs[path] = 0.3
    operations["copies"] = {"op": "same_bytes", "source": "publish", "other": "receive", "item": item}
    costs["copies"] = 1
    return operations, costs


def fixture_reader(revision, evidence):
    """Reuse complete records (including unknowns) only inside this one evaluation."""
    @cache
    def inventory(stage, item):
        log = stage + ".log"
        prefix = f"CI-TRANSFER {stage} "
        try:
            rows = evidence.log(log).decode().splitlines()
            if len(rows) != 1 or not rows[0].startswith(prefix):
                raise Unavailable("Expected the complete stage record")
            record = json.loads(rows[0][len(prefix):])
            if not isinstance(record, dict):
                raise Unavailable("Invalid stage record")
            return item_fact(record.get("inventory"), item, log)
        except (Unavailable, ValueError, OSError) as err:
            return Fact(None, log, str(err))

    def observe(operation):
        item, source = operation["item"], operation["source"]
        if operation["op"] == "contains":
            return inventory(source, item)
        if operation["op"] == "equals":
            try:
                name = json.loads(revision.file(source))[operation["path"]]
                if not isinstance(name, str):
                    raise Unavailable("Expected a filename")
                return Fact("yes" if name == item else "no", source, name)
            except (Unavailable, ValueError, OSError, TypeError, KeyError) as err:
                return Fact(None, source, str(err))
        if operation["op"] == "same_bytes":
            a, b = inventory(source, item), inventory(operation["other"], item)
            reference = a.source + " + " + b.source
            if a.value != "yes" or b.value != "yes":
                return Fact(None, reference, "Both copies are required")
            return Fact("yes" if a.detail == b.detail else "no", reference, "SHA-256")
        raise ValueError("Unsupported operation")

    return observe


def evaluate(folder, plan, operations, costs, policy):
    revision = Revision(folder / "project")
    evidence = Evidence((folder / "logs").glob("*.log"))
    observe = fixture_reader(revision, evidence)
    budget = Budget(max_model_calls=0)
    probes = [Probe(k, costs[k]) for k in plan.probes]
    facts, trace = {}, []
    while True:
        active, rejected = compare(plan.hypotheses, facts)
        if not active:
            status = "no_supported_hypothesis"
            break
        if len(active) == 1 and confirmed(active[0], facts):
            status = "supported_by_plan"
            break
        decision = select(probes, active, facts, policy=policy, remaining_seconds=budget.remaining(),
                          remaining_probes=budget.max_probes - budget.probes)
        if not decision.chosen:
            status = "budget_exhausted" if decision.budget_exhausted else "insufficient_evidence"
            break
        key = decision.chosen.probe.key
        started = time.monotonic()
        budget.probes += 1
        facts[key] = observe(operations[key])
        trace.append({"probe": key, "seconds": time.monotonic() - started, "fact": asdict(facts[key]),
                      "before": [h.key for h in active], "separated_pairs": decision.chosen.separated_pairs,
                      "scores": {c.probe.key: c.score for c in decision.candidates}})
    return {"sha": revision.sha, "policy": policy, "status": status, "trace": trace, "rejected": rejected,
            "open": [h.key for h in active], "location": active[0].location if status == "supported_by_plan" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory for fixtures and reports")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replay", type=Path, help="JSON array with a plan and optional correction")
    group.add_argument("--provider", choices=["chat-completions"], help="opt in to a live model (default: replay)")
    args = parser.parse_args()
    provider = ChatCompletions.configured() if args.provider else Replay(read_json(args.replay or REPLAY))
    args.out.mkdir(parents=True)
    operations, costs = catalogue(read_json(TEMPLATE / "contract.json")["artifact"])
    budget = Budget(max_model_calls=2, max_tokens=16000)
    plan, events = request_plan(Adviser(provider), symptom=SYMPTOM, locations=STAGES, operations=operations,
                                facts={}, budget=budget)
    write_json(args.out / "plan.json", {"provider": args.provider or "replay", "model": provider.model,
                                        "events": events, "costs": costs, "operations": operations,
                                        "plan": asdict(plan) if plan else None, "usage": budget.usage()})
    if not plan:
        print(events[-1]["status"])
        return 2

    # Generate the incidents only after receiving the shared plan. No gold labels enter the request.
    rows = []
    for case, slot in enumerate(("a", "b", "c"), 1):
        folder = args.out / f"{case:02d}"
        prepare(folder, slot)
        for policy in ("adaptive", "fixed"):
            report = evaluate(folder, plan, operations, costs, policy)
            write_json(folder / f"{policy}.json", report)
            rows.append({"incident": folder.name, "policy": policy, "location": report["location"],
                         "status": report["status"], "probes": [s["probe"] for s in report["trace"]]})
    write_json(args.out / "summary.json", rows)
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
