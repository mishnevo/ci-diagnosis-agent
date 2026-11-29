"""Model-directed incident investigation. The protocol defines operations, never causes."""
import hashlib
import json

from .investigation import Unavailable
from .open_sources import clean, excerpt, observe


class Replay:
    """Externally supplied model responses for protocol experiments without an API key."""
    model = "replay"

    def __init__(self, turns):
        if not isinstance(turns, list) or not all(isinstance(t, dict) for t in turns):
            raise ValueError("A replay file must be a JSON array of model responses")
        self.turns = iter(turns)

    def complete(self, messages, max_output, timeout):
        try:
            value = next(self.turns)
        except StopIteration as e:
            raise ValueError("Replay ended before a final response") from e
        return value, None


def phrase(value, label, limit=900):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("Expected short nonempty text for " + label)
    return clean(value.strip())


def supported(reply, observations):
    cause = phrase(reply.get("cause"), "cause")
    refs = reply.get("evidence")
    if not isinstance(refs, list) or not 1 <= len(refs) <= 12:
        raise ValueError("Cite at least one observed excerpt")
    citations = []
    for ref in refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("id"), str):
            raise ValueError("Invalid evidence reference")
        obs = observations.get(ref["id"])
        quote = phrase(ref.get("quote"), "evidence quote", 500)
        if not obs or not any(ch.isalnum() for ch in quote) or quote not in obs["text"]:
            raise ValueError("Quote is absent from its cited observation")
        citations.append({"id": ref["id"], "quote": quote})
    if not any(observations[row["id"]]["tool"] in {"log", "file", "artifact", "changes"} for row in citations):
        raise ValueError("A file listing alone cannot support a diagnosis")
    return {"cause": cause, "evidence": citations}


def investigate(revision, source, adviser, budget, verifier=None, symptom=""):
    observations, events, history, attempts, logs = {}, [], [], [], {}
    seen_queries, seen_patches = {}, set()
    context = {**source.context, "sha": revision.sha, "comparison_sha": revision.base,
               "symptom": clean(symptom), "verification": None}
    result = {"mode": "open", "model": adviser.transport.model, "context": context, "observations": observations,
              "events": events, "attempts": attempts, "diagnosis": None}

    def finish(status, reason=""):
        return {**result, "status": status, "reason": clean(reason), "usage": budget.usage()}

    def check_logs(run, label):
        names = []
        for c in run["checks"]:
            name = f"@{label}/{c['name']}"
            logs[name] = c.pop("_full_output", c.get("output", str(c.get("detail"))))
            names.append({"name": name, "state": c["state"]})
        return names

    if verifier:
        contract = verifier.contract
        base = result["baseline"] = verifier.run(None, budget)
        context["verification"] = {"target": contract.target, "editable": contract.editable,
                                   "protected": contract.protected, "logs": check_logs(base, "original"),
                                   "image_id": getattr(verifier, "image", None)}
        if any(c["state"] == "unavailable" for c in base["checks"]):
            return finish("verification_unavailable", "Baseline checks could not execute")
        target = next(c for c in base["checks"] if c["name"] == contract.target)
        if target["state"] != "failed" or not target["matches_failure"]:
            return finish("not_reproduced", "Original target did not reproduce the required failure")

    while budget.remaining(reserve=True) > 0 and budget.model_calls < budget.max_model_calls:
        payload = {"incident": context, "history": history}
        reply, event = adviser.ask("open", payload, budget)
        events.append(event)
        if event["status"] != "received":
            return finish(event["status"], "No usable provider response")
        kind = reply.get("kind")
        try:
            if kind == "stop":
                return finish("insufficient_evidence", phrase(reply.get("reason"), "reason"))
            if kind == "inspect":
                goal = phrase(reply.get("hypothesis"), "hypothesis")
                expect = phrase(reply.get("expect"), "expected observation")
                tool, args = reply.get("tool"), reply.get("args", {})
                if not isinstance(tool, str) or not isinstance(args, dict):
                    raise ValueError("Expected a tool name and arguments")
                signature = json.dumps([tool, args], sort_keys=True)
                action = {"hypothesis": goal, "expect": expect, "tool": tool, "args": args}
                event.update(action)
                if signature in seen_queries:
                    raise ValueError("Query already attempted: " + seen_queries[signature])
                if budget.probes >= budget.max_probes:
                    return finish("budget_exhausted", "Observation limit reached")
                budget.probes += 1
                seen_queries[signature] = "unavailable"
                if tool == "log" and isinstance(args.get("name"), str) and args["name"] in logs:
                    if set(args) - {"name", "start", "find"}:
                        raise ValueError("Unknown log arguments")
                    data = excerpt(logs[args["name"]], args.get("start", 1), args.get("find", ""))
                else:
                    data = observe(revision, source, tool, args)
                key = f"E{len(observations)+1}"
                observations[key] = {**action, "text": data}
                seen_queries[signature] = event["observation"] = key
                history.append({**action, "id": key, "text": data})
                continue
            if kind not in ("diagnose", "propose"):
                raise ValueError("Unknown response kind")
            finding = supported(reply, observations)
            result["diagnosis"] = finding
            event.update({"kind": kind, **finding})
            if kind == "diagnose" or not verifier:
                return finish("diagnosis_only", "Conclusion with source citations; repair unverified")
            patch = reply.get("patch")
            if not isinstance(patch, str) or not 1 <= len(patch) <= 48000:
                raise ValueError("Missing or oversized unified diff")
            digest = hashlib.sha256(patch.encode()).hexdigest()
            if digest in seen_patches:
                raise ValueError("This exact candidate was already attempted")
            if budget.reruns >= budget.max_reruns or not budget.remaining():
                return finish("budget_exhausted", "Verification budget exhausted")
            seen_patches.add(digest)
            budget.reruns += 1
            attempt = {"patch": patch, "sha256": digest, "diagnosis": finding}
            attempts.append(attempt)
            try:
                outcome = verifier.run(patch, budget)
            except ValueError as e:
                attempt["rejected"] = str(e)
                raise
            attempt["verification"] = outcome
            candidate_logs = check_logs(outcome, f"candidate{len(attempts)}")
            if outcome["passed"]:
                return finish("verified_repair")
            if any(c["state"] == "unavailable" for c in outcome["checks"]):
                return finish("verification_unavailable", "Candidate check could not execute")
            feedback = {"candidate": digest, "patch": patch, "outcome": "failed", "logs": candidate_logs}
            history.append({**finding, **feedback})
            event["outcome"] = "failed"
        except (ValueError, TypeError, Unavailable) as e:
            event["feedback"] = clean(str(e))[:600]
            history.append({"feedback": event["feedback"], "last_action": {
                k: reply[k] for k in ("kind", "tool", "args", "hypothesis", "expect", "cause", "evidence") if k in reply}})
    return finish("budget_exhausted", "Time, tokens or model-turn limit reached")
