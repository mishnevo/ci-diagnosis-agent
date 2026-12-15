"""Stateful diagnosis over a revision-bound graph. Repairs remain in open_investigation."""

import time
from dataclasses import asdict, replace
from itertools import combinations

from .open_plan import request_plan
from .selection import compare, confirmed, select


def _extend(memory, plan, facts):
    """IDs in a reply may be reused. Evidence and previously rejected versions persist."""
    added, retrospective = [], []
    for h in plan.hypotheses:
        if any((v.location, v.predictions, v.required) == (h.location, h.predictions, h.required)
               for v in memory.values()):
            continue
        key = h.key if h.key not in memory else f"{h.key}.{len(memory) + 1}"
        if confirmed(h, facts):
            retrospective.append(asdict(h))
            continue
        memory[key] = replace(h, key=key)
        added.append(key)
    return added, retrospective


def _resolved(active, facts, graph):
    if not active or not all(confirmed(h, facts) for h in active):
        return False
    # A compound diagnosis needs independent direct witnesses for distinct locations.
    # Shared explanations of the same observations remain an open question.
    def witnesses(h):
        return {graph.operations[key][side] for key in h.required
                for side in ("source", "other") if side in graph.operations[key]}

    for a, b in combinations(active, 2):
        if a.location == b.location or not witnesses(a).isdisjoint(witnesses(b)):
            return False
        if any(a.predictions[k] != b.predictions[k] for k in a.predictions.keys() & b.predictions.keys()):
            return False
    return True


def _question(active, facts):
    if not active:
        return "Every proposed explanation conflicts with the observations. Which other cause fits?"
    missing = sorted({q for h in active for q in h.required if q not in facts or facts[q].value is None})
    if missing:
        return "Missing direct evidence for " + ", ".join(missing)
    return "Which observation distinguishes the remaining explanations?"


def indistinguishable_tests(operations, active, facts):
    """Each unread test has the same explicit prediction across all surviving hypotheses."""
    pending = operations.keys() - facts.keys()
    if not pending or len(active) < 2 or any(op["op"] != "passed" for op in operations.values()):
        return False
    if any(f.value is None for f in facts.values()) or not all(confirmed(h, facts) for h in active):
        return False
    # A zero separation score can also mean that a prediction was omitted.
    for key in pending:
        expected = active[0].predictions.get(key)
        if not expected or any(h.predictions.get(key) != expected for h in active[1:]):
            return False
    return True


def observe_fact(graph, reader, key, result, *, diagnostic=True):
    op = graph.operations[key]
    fact = reader.read(op)
    observations = result["observations"]
    ref = f"E{len(observations) + 1}"
    aliases = [op[k] for k in ("source", "other") if k in op]
    observations[ref] = {
        "probe": key, "tool": graph.sources[op["source"]]["kind"], "args": op,
        "scope": graph.scope, "sources": aliases, "complete": fact.value is not None, "fact": asdict(fact),
        "text": f"1: {key} = {fact.value or 'unknown'} ({fact.detail})",
    }
    if not diagnostic:
        # A manual query is not a planner decision or a raw source-code excerpt.
        observations[ref].pop("probe")
        observations[ref].update(tool="fact", args={"key": key})
    return fact, ref


def diagnose(graph, reader, adviser, budget, result):
    """Return supported explanations or an explicit reason to stop, and record each decision."""
    facts, memory, refs = {}, {}, {}
    plans, trace = [], []
    result.update(graph=graph.snapshot(), plans=plans, trace=trace, references=refs, open=[], rejected={})
    last_request = -1
    packet = result["context"].get("comparison")
    forget = result.get("ablation") == "memory"
    while True:
        active, rejected = compare(memory.values(), facts)
        result.update(open=[h.key for h in active], rejected=rejected)
        if budget.remaining() <= 0:
            return [], "budget_exhausted", "Investigation time exhausted"
        if _resolved(active, facts, graph):
            return active, "confirmed", ""
        seconds = budget.remaining(reserve=True)
        remaining = budget.max_probes - budget.probes
        decision = select(graph.probes, active, facts, policy=result["policy"],
                          remaining_seconds=seconds, remaining_probes=remaining)
        if decision.budget_exhausted or remaining <= 0 or seconds <= 0:
            return [], "budget_exhausted", "No budget left for diagnosis after reserving verification time"

        if not decision.chosen:
            question = _question(active, facts) if plans else "Which hypotheses explain the incident?"
            result["question"] = question
            # A new plan must require an unobserved operation. An unknown
            # answer also consumes its probe. The memory ablation can reread.
            if not forget and graph.operations.keys() <= facts.keys():
                result["planner_stop"] = "catalogue_exhausted"
                return [], "insufficient_evidence", "No unobserved operation remains. " + question
            # At most one expansion per evidence state. A reformulation is not a new observation.
            if last_request == len(trace):
                return [], "insufficient_evidence", question
            last_request = len(trace)
            context = {"scope": graph.scope, "order": graph.order, "transfers": graph.transfers,
                       "question": question}
            if packet:
                context["comparison"] = packet
            if forget:
                context["observed_text"] = [v["text"] for v in result["observations"].values()]
                context["transfers"] = [{**e, "state": "declared", "evidence": []} for e in graph.transfers]
            else:
                context.update(known=[asdict(h) for h in memory.values()], rejected=rejected, references=refs)
            plan, events = request_plan(adviser, symptom=result["context"]["symptom"],
                                        operations=graph.operations, locations=packet["locations"] if packet else graph.sources,
                                        facts={} if forget else facts,
                                        budget=budget, context=context)
            result["events"].extend(events)
            if plan is None:
                last = events[-1]
                # An exhausted schema retry is a model outcome, not a transport outage.
                status = "budget_exhausted" if last["status"] == "budget_exceeded" else last["status"]
                return [], status, last.get("reason") or last.get("feedback") or question
            if forget and plans:
                memory.clear()
                facts.clear()
                refs.clear()
                graph.update(facts, refs)
            added, retrospective = _extend(memory, plan, facts)
            plans.append({"event": len(result["events"]) - 1, "after_probes": len(trace),
                          "retrospective": retrospective,
                          "question": question, "added": added, "hypotheses": [asdict(h) for h in memory.values()]})
            if not added:
                if retrospective:
                    result["question"] = "Which new observation can test the retrospective explanation?"
                    return [], "insufficient_evidence", result["question"]
                # Only a valid duplicate expansion can establish this boundary.
                # Keep the unread tests out of the evidence and the diagnosis open.
                if not forget and indistinguishable_tests(graph.operations, active, facts):
                    result["planner_stop"] = "indistinguishable_tests"
                return [], "insufficient_evidence", question
            result.pop("question")
            continue

        winner = decision.chosen
        key = winner.probe.key
        started = time.monotonic()
        budget.probes += 1
        facts[key], refs[key] = observe_fact(graph, reader, key, result)
        elapsed = time.monotonic() - started
        graph.update(facts, refs)
        after, exclusions = compare(memory.values(), facts)
        result.update(open=[h.key for h in after], rejected=exclusions)
        trace.append({"plan": len(plans) - 1, "probe": key, "before": [h.key for h in active],
                      "after": result["open"], "rejected": exclusions, "separated_pairs": winner.separated_pairs,
                      "scores": {c.probe.key: c.score for c in decision.candidates}, "seconds": elapsed,
                      "remaining_seconds": seconds, "remaining_probes": remaining,
                      "remaining_after": {"seconds": budget.remaining(reserve=True),
                                          "probes": budget.max_probes - budget.probes,
                                          "api_calls": budget.max_api_calls - budget.api_calls,
                                          "tokens": budget.max_tokens - budget.charged_tokens,
                                          "model_calls": budget.max_model_calls - budget.model_calls},
                      "observation": refs[key], "fact": asdict(facts[key])})
        if result["policy"] == "reserve":
            trace[-1]["reserve_candidates"] = list(decision.reserve_candidates)
        if facts[key].value is None and facts[key].detail == "API budget exhausted":
            return [], "budget_exhausted", facts[key].detail
