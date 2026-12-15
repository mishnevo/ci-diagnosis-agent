"""Replay probe selection using only saved plans, budgets and observations."""

import argparse
import math
from pathlib import Path

from ci_agent.graph_investigation import indistinguishable_tests
from ci_agent.observations import read_json
from ci_agent.open_plan import Explanation
from ci_agent.selection import GRAPH_POLICIES, Fact, Probe, compare, select


def _plans(plans, operations, forget=False):
    history = []
    previous = []
    for index, plan in enumerate(plans):
        if forget:
            previous = []
        versions = [Explanation(**row) for row in plan["hypotheses"]]
        if versions[:len(previous)] != previous or len({h.key for h in versions}) != len(versions):
            raise ValueError(f"Plan {index}: hypotheses must be appended with unique keys")
        for h in versions[len(previous):]:
            if (not isinstance(h.key, str) or not isinstance(h.required, (list, tuple)) or not h.required
                    or not set(h.required) <= h.predictions.keys() <= operations.keys()
                    or any(tuple(a) not in (("yes",), ("no",)) for a in h.predictions.values())):
                raise ValueError(f"Plan {index}: invalid predictions or required probes")
        history.append(versions)
        previous = versions
    return history


def _check_duplicate_stop(report, plans, previous, facts):
    # This expansion has no following probe, so the step loop never visits it.
    if (report.get("ablation") == "memory" or previous < 0
            or previous != len(plans) - 2 or plans[-1] != plans[previous]):
        raise ValueError("Expected a duplicate final plan")
    last, events = report["plans"][-1], report["events"]
    prior, index = report["plans"][previous]["event"], last["event"]
    if (type(prior) is not int or type(index) is not int or not 0 <= prior < index < len(events)
            or events[index]["phase"] != "plan" or events[index]["status"] != "received"):
        raise ValueError("Expected a successful replan event")
    remaining = report["trace"][-1]["remaining_after"]
    if remaining["probes"] <= 0 or remaining["seconds"] <= 0:
        raise ValueError("No budget for a final replan")
    active, _ = compare(plans[-1], facts)
    if (last["after_probes"] != len(report["trace"]) or last["added"] or last["retrospective"]
            or not indistinguishable_tests(report["graph"]["operations"], active, facts)):
        raise ValueError("Invalid stop on indistinguishable tests")


def _replay(report):
    policy, graph = report["policy"], report["graph"]
    if policy not in GRAPH_POLICIES:
        raise ValueError("Unknown selection policy")
    operations, costs = graph["operations"], graph["costs"]
    if not isinstance(report["plans"], list) or not isinstance(report["trace"], list):
        raise ValueError("Expected arrays of plans and trace steps")
    if not isinstance(operations, dict) or any(type(costs[k]) not in (int, float) for k in operations):
        raise ValueError("Expected operation keys with numeric costs")
    order = graph.get("probe_order", list(operations))
    if len(order) != len(operations) or set(order) != set(operations):
        raise ValueError("Invalid probe registry order")
    probes = [Probe(key, costs[key]) for key in order]
    forget = report.get("ablation") == "memory"
    plans = _plans(report["plans"], operations, forget)
    # Repair tools may also contribute observations outside the diagnostic trace.
    observations = {k: v for k, v in report["observations"].items() if "probe" in v}
    facts = {}
    previous = -1
    for number, step in enumerate(report["trace"], 1):
        index = step["plan"]
        if type(index) is not int or not previous <= index < len(plans):
            raise ValueError(f"Step {number}: invalid plan index")
        if index != previous and report["plans"][index].get("after_probes", number - 1) != number - 1:
            raise ValueError(f"Step {number}: plan started with the wrong evidence")
        if index != previous and forget:
            facts.clear()
        previous = index
        seconds, count = step["remaining_seconds"], step["remaining_probes"]
        if type(count) is not int or type(seconds) not in (int, float) or not math.isfinite(seconds):
            raise ValueError(f"Step {number}: invalid budget")
        if "remaining_after" in step and (step["remaining_after"]["probes"] != count - 1
                                          or not 0 <= step["remaining_after"]["seconds"] <= seconds):
            raise ValueError(f"Step {number}: inconsistent budget after probe")
        active, _ = compare(plans[index], facts)
        if step["before"] != [h.key for h in active]:
            raise ValueError(f"Step {number}: incorrect active hypotheses before probe")
        decision = select(probes, active, facts, policy=policy,
                          remaining_seconds=seconds, remaining_probes=count)
        chosen = decision.chosen
        if policy == "reserve" and step.get("reserve_candidates") != list(decision.reserve_candidates):
            raise ValueError(f"Step {number}: incorrect reserve candidates")
        if chosen is None or chosen.probe.key != step["probe"]:
            raise ValueError(f"Step {number}: incorrect probe selection")
        if (step["scores"] != {c.probe.key: c.score for c in decision.candidates}
                or any(type(v) not in (int, float) for v in step["scores"].values())):
            raise ValueError(f"Step {number}: incorrect candidate scores")
        if type(step["separated_pairs"]) is not int or step["separated_pairs"] != chosen.separated_pairs:
            raise ValueError(f"Step {number}: incorrect separated_pairs")

        observation = observations.pop(step["observation"], None)
        if not observation or observation["probe"] != step["probe"] or observation["fact"] != step["fact"]:
            raise ValueError(f"Step {number}: missing or inconsistent observation")
        fact = Fact(**observation["fact"])
        if (fact.value not in ("yes", "no", None) or not isinstance(fact.source, str)
                or not isinstance(fact.detail, str)):
            raise ValueError(f"Step {number}: invalid fact")
        facts[step["probe"]] = fact
        active, excluded = compare(plans[index], facts)
        if step.get("rejected", excluded) != excluded:
            raise ValueError(f"Step {number}: incorrect rejection reasons")
        if step["after"] != [h.key for h in active]:
            raise ValueError(f"Step {number}: incorrect active hypotheses after probe")
    if observations:
        raise ValueError("Diagnostic observations missing from trace")
    if plans:
        if forget and previous != len(plans) - 1:
            facts.clear()
        active, excluded = compare(plans[-1], facts)
        if "open" in report and (report["open"] != [h.key for h in active] or report["rejected"] != excluded):
            raise ValueError("Inconsistent final hypotheses")
    if report.get("planner_stop") == "catalogue_exhausted" and (forget or operations.keys() - facts.keys()):
        raise ValueError("Unread operations at catalogue exhaustion")
    if report.get("planner_stop") == "indistinguishable_tests":
        _check_duplicate_stop(report, plans, previous, facts)
    return len(report["trace"])


def check(report) -> int:
    """Return the number of replayed steps, raising ValueError on a mismatch."""
    try:
        if "run" in report and "investigation" in report:
            report = report["investigation"]
        return _replay(report)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Malformed investigation report: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        count = check(read_json(args.report))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Verified {count} probe selections")


if __name__ == "__main__":
    main()
