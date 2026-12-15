"""Model-directed incident investigation. The protocol defines operations, never causes."""
import hashlib
import json

from . import action_policy, outcome_review
from .edit_scope import UnsupportedEdit
from .graph_investigation import diagnose, observe_fact
from .graph_sources import FactReader
from .investigation import Unavailable
from .localization import validate_localization
from .open_sources import clean, excerpt, observe
from .selection import GRAPH_POLICIES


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


def _candidate(reply, seen):
    patch = reply.get("patch")
    if not isinstance(patch, str) or not patch.strip() or len(patch) > 48000:
        raise ValueError("Missing or oversized unified diff")
    patch = patch.rstrip("\n") + "\n"
    digest = hashlib.sha256(patch.encode()).hexdigest()
    if digest in seen:
        raise ValueError("This exact candidate was already attempted")
    return patch, digest


def supported(reply, observations, *, limit=12):
    cause = phrase(reply.get("cause"), "cause")
    refs = reply.get("evidence")
    if not isinstance(refs, list) or not 1 <= len(refs) <= limit:
        raise ValueError("Cite at least one observed excerpt")
    citations = []
    for ref in refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("id"), str):
            raise ValueError("Invalid evidence reference")
        obs = observations.get(ref["id"])
        if not obs:
            raise ValueError(f"Unknown observation {ref['id']}. Cite an ID already returned by inspect.")
        if "line" in ref:
            number = ref["line"]
            if type(number) is not int or number < 1:
                raise ValueError("A citation needs a positive integer line number")
            prefix = f"{number}: "
            line = next((row[len(prefix):] for row in obs["text"].splitlines() if row.startswith(prefix)), "")
            if not any(ch.isalnum() for ch in line):
                raise ValueError(f"Line {number} is empty or absent in {ref['id']}. Use a displayed source line.")
            if "quote" in ref and phrase(ref["quote"], "evidence quote", 500) not in line:
                raise ValueError(f"Quote is absent from {ref['id']} line {number}. Check the cited line.")
            citations.append({"id": ref["id"], "line": number, "quote": line})
            continue
        quote = phrase(ref.get("quote"), "evidence quote", 500)
        if not any(ch.isalnum() for ch in quote) or quote not in obs["text"]:
            raise ValueError(f"Quote is absent from {ref['id']}. Cite its displayed line number instead.")
        citations.append({"id": ref["id"], "quote": quote})
    if not any(observations[row["id"]]["tool"] in {"log", "file", "artifact", "changes", "junit", "fact"}
               for row in citations):
        raise ValueError("A file listing alone cannot support a diagnosis")
    return {"cause": cause, "evidence": citations}


def _read_tool(revision, source, logs, tool, args):
    """Resolve ordinary evidence and isolated verification logs in either policy."""
    if tool == "log" and isinstance(args.get("name"), str) and args["name"] in logs:
        if set(args) - {"name", "start", "find"}:
            raise ValueError("Unknown log arguments")
        return excerpt(logs[args["name"]], args.get("start", 1), args.get("find", ""))
    return observe(revision, source, tool, args)


def _findings(versions, result):
    findings = []
    for version in versions:
        refs = [{"id": result["references"][q], "line": 1} for q in version.required]
        finding = supported({"cause": version.cause, "evidence": refs}, result["observations"], limit=16)
        findings.append({**finding, "location": version.location, "hypothesis": version.key})
    return findings


def investigate(revision, source, adviser, budget, verifier=None, symptom="", *, policy="model", graph=None,
                comparison=None, ablation=None):
    if (policy not in ("model", *GRAPH_POLICIES) or (policy != "model" and graph is None)
            or (policy == "model" and graph is not None and comparison is None)):
        raise ValueError("Choose model without a graph, or adaptive/fixed/reserve with a graph")
    if ablation is not None and (comparison is None or policy != "adaptive"
                                 or ablation not in ("graph", "memory", "precheck")):
        raise ValueError("An ablation requires a controlled adaptive comparison")
    observations, events, history, attempts, logs = {}, [], [], [], {}
    seen_queries, seen_patches = {}, set()
    marker_only = verifier is not None and getattr(verifier.contract, "recommendation_only", False)
    response = getattr(verifier.contract, "response", {}) if verifier else {}
    repair = verifier is not None and budget.max_reruns > 0 and not marker_only
    requested_patch = False
    new_failure = None
    context = {**source.context, "sha": revision.sha, "comparison_sha": revision.base,
               "symptom": clean(symptom), "objective": "repair" if repair else "diagnose", "verification": None}
    result = {"mode": "open", "model": adviser.transport.model, "context": context, "observations": observations,
              "events": events, "attempts": attempts, "diagnosis": None}
    if response:
        result.update(actions=[], retries=[])
        context.update(response=action_policy.public(response), objective="respond")
    if comparison is not None:
        if (graph is None or comparison.get("sha") != revision.sha
                or comparison.get("operations") != graph.operations):
            raise ValueError("Comparison packet must match the incident revision and operations")
        if ablation == "graph" and "workflow" in comparison:
            workflow = {**comparison["workflow"], "order": [], "links": [], "archives": {},
                        "omitted_transfer_probes": 0}
            comparison = {**comparison, "workflow": workflow}
        context["comparison"] = comparison
        result["ablation"] = ablation
    planned = policy != "model"
    review = None
    terminal, review_reads = False, 0
    if graph is not None:
        graph = graph.bind(revision, source)
        if ablation == "graph":
            # Keep the flat operation catalogue, costs and budget identical.
            graph.order, graph.transfers = [], []
        if planned:
            result.update(policy=policy, graph=graph.snapshot(), plans=[], trace=[])

    def finish(status, reason=""):
        if status == "diagnosis_only" and marker_only and not response:
            reason = "At least one check has only a success marker and no independent test or artifact evidence"
        if review and status not in ("diagnosis_only", "verified_repair", "recommendation", "proposed",
                                     "retry_succeeded", "retry_failed"):
            # A failed proposal can stay in the audit trail, but must not
            # become a diagnosis attached to a later question or abstention.
            result["diagnosis"] = None
        usage = budget.usage()
        if response:
            usage["retries"] = budget.retries
        return {**result, "status": status, "reason": clean(reason), "usage": usage}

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
                                   "fields": getattr(contract, "fields", {}),
                                   "image_id": getattr(verifier, "image", None)}
        if any(c["state"] == "unavailable" for c in base["checks"]):
            return finish("verification_unavailable", "Baseline checks could not execute")
        target = next(c for c in base["checks"] if c["name"] == contract.target)
        if target["state"] != "failed" or not target["matches_failure"]:
            return finish("not_reproduced", "Original target did not reproduce the required failure")
        if "reproduction" in target:
            if target["reproduction"]["state"] == "unknown":
                return finish("verification_unavailable", "Original test report is unavailable or incomplete")
            if target["reproduction"]["state"] != "passed":
                return finish("not_reproduced", "No required test recorded the original failure")

    if graph is not None:
        reader = FactReader(revision, source, graph.sources, logs)
    if planned:
        versions, status, reason = diagnose(graph, reader, adviser, budget, result)
        findings = _findings(versions, result)
        if not versions:
            if status != "insufficient_evidence" or not response:
                return finish(status, reason)
            terminal = response.get("disputed") is True
            evidence = outcome_review.exhausted_basis(result, graph, target, terminal)
            if not evidence or not (terminal or repair):
                return finish(status, reason)
            result["planner_question"] = result.pop("question")
            review = outcome_review.review_context(evidence, terminal=terminal, comparison=comparison is not None)
        else:
            # Matching a pattern of passing/failing tests does not identify
            # the cause, even if it eliminated every other model hypothesis.
            direct, matched = [], []
            for version, finding in zip(versions, findings):
                if outcome_review.outcomes_only(version, graph):
                    matched.append({**finding, "cause_verified": False})
                else:
                    direct.append(finding)
            if matched:
                result["matched_hypotheses"] = matched
            if direct:
                result["findings"] = direct
            if len(findings) > 1:
                if matched:
                    return finish("insufficient_evidence", "Test outcomes do not establish independent causes")
                result["compound"] = True
                return finish("diagnosis_only", "Independent findings require separate review")
            if matched:
                if not repair and not response:
                    return finish("insufficient_evidence", "A test outcome alone cannot establish a cause")
                evidence = outcome_review.matched_basis(result, graph, target, matched[0]["evidence"])
                if not evidence:
                    return finish("insufficient_evidence", "No observation of the reproduced target test failure")
                review = outcome_review.review_context(evidence, terminal=False, comparison=comparison is not None)
            else:
                result["diagnosis"] = context["confirmed"] = direct[0]
                if not repair and not response:
                    return finish("diagnosis_only", "Required observations confirmed within the proposed hypotheses")
        history.extend({"id": ref, **entry} for ref, entry in observations.items())
        if review:
            if response and not marker_only:
                outcome_review.enable_retry_log(review, response, contract.target, logs, budget)
            context["matched_evidence"] = review
        else:
            history.append({"feedback": "Use incident.confirmed as the diagnosis. Inspect relevant files, then "
                            "propose a minimal patch, citing the required observed evidence. If unsafe, stop."})
        requested_patch = True

    while budget.remaining(reserve=True) > 0 and budget.model_calls < budget.max_model_calls:
        payload = {"incident": context, "history": history}
        reply, event = adviser.ask("open", payload, budget)
        events.append(event)
        if review and event["status"] in ("received", "invalid_response") and (
                budget.remaining(reserve=True) <= 0 or budget.charged_tokens > budget.max_tokens):
            return finish("budget_exhausted", "Outcome review exceeded the remaining budget")
        if event["status"] == "invalid_response":
            if terminal:
                return finish("invalid_response", "Expected a single clarification")
            if len(events) > 1 and events[-2]["status"] == "invalid_response":
                return finish("invalid_response", "Two consecutive responses did not contain a JSON action")
            event["feedback"] = "Your response was empty or malformed. Return exactly one JSON action, without Markdown."
            history.append({"feedback": event["feedback"]})
            continue
        if event["status"] != "received":
            if planned and event["status"] == "budget_exceeded":
                return finish("budget_exhausted", "Token budget exceeded during repair")
            return finish(event["status"], "No usable provider response")
        kind = reply.get("kind")
        try:
            if terminal and kind not in ("clarify", "stop"):
                return finish("invalid_response", "The final clarification cannot trigger another action")
            if kind == "stop":
                if terminal and set(reply) != {"kind", "reason"}:
                    return finish("invalid_response", "Do not combine stop with another action")
                if planned and not review:
                    return finish("diagnosis_only", phrase(reply.get("reason"), "reason"))
                return finish("insufficient_evidence", phrase(reply.get("reason"), "reason"))
            if kind == "inspect":
                goal = phrase(reply.get("hypothesis"), "hypothesis")
                expect = phrase(reply.get("expect"), "expected observation")
                tool, args = reply.get("tool"), reply.get("args", {})
                if not isinstance(tool, str) or not isinstance(args, dict):
                    raise ValueError("Expected a tool name and arguments")
                if review:
                    retry_log = (tool == "log" and "retry_log" in review and args.get("name") == review["retry_log"])
                    if tool != "file" and not retry_log:
                        raise ValueError("Only inspect a source file or the authorised retry log")
                    if review_reads >= outcome_review.MAX_SOURCE_READS:
                        return finish("insufficient_evidence", "Source review limit reached")
                signature = json.dumps([tool, args], sort_keys=True)
                action = {"hypothesis": goal, "expect": expect, "tool": tool, "args": args}
                event.update(action)
                if signature in seen_queries:
                    raise ValueError("Query already attempted: " + seen_queries[signature])
                if budget.probes >= budget.max_probes:
                    return finish("budget_exhausted", "Observation limit reached")
                budget.probes += 1
                if review:
                    review_reads += 1
                seen_queries[signature] = "unavailable"
                if comparison is not None and tool == "fact":
                    if set(args) != {"key"} or not isinstance(args["key"], str) or args["key"] not in graph.operations:
                        raise ValueError("Choose a key from incident.comparison.operations")
                    _, ref = observe_fact(graph, reader, args["key"], result, diagnostic=False)
                    seen_queries[signature] = event["observation"] = ref
                    history.append({**action, "id": ref, "text": observations[ref]["text"]})
                    continue
                data = _read_tool(revision, source, logs, tool, args)
                key = f"E{len(observations)+1}"
                observations[key] = {**action, "text": data}
                seen_queries[signature] = event["observation"] = key
                history.append({**action, "id": key, "text": data})
                continue
            if kind not in ("diagnose", "propose") and not (response and kind in ("retry", "clarify")):
                raise ValueError("Choose a supported action for the current objective")
            candidate = _candidate(reply, seen_patches) if review and kind == "propose" else None
            finding = supported(reply, observations, limit=24 if planned or comparison is not None else 12)
            cited = finding
            if planned and not budget.retries:
                basis = review or context["confirmed"]
                required = {ref["id"] for ref in basis["evidence"]}
                if not required <= {ref["id"] for ref in finding["evidence"]}:
                    raise ValueError("Cite every required observation in the incident evidence")
                if not review:
                    finding = context["confirmed"]
                elif kind in ("retry", "clarify"):
                    finding = outcome_review.non_edit(reply, cited, comparison)
                else:
                    finding = outcome_review.grounded(reply, cited, observations, comparison)
            if comparison is not None and not review:
                # Check the raw reply before a second action can be lost in the final proposal.
                if kind == "clarify":
                    outcome_review.validate_non_edit(reply)
                details = validate_localization(reply, comparison, confirmed=finding.get("location"))
                finding = {**finding, **details}
            if response:
                if kind == "clarify":
                    question = phrase(reply.get("question"), "developer question")
                    if not question.endswith("?") or not any(c.isalpha() if review else c.isalnum() for c in question):
                        raise ValueError("Ask a concrete question ending in a question mark")
                action, reason = action_policy.choose(
                    response, kind=kind, target=contract.target, original=logs["@original/" + contract.target],
                    finding=cited, observations=observations, budget=budget, can_verify=not marker_only,
                    new_failure=new_failure)
                decision = {"action": action, "reason": reason, "event": len(events) - 1,
                            "evidence": [ref["id"] for ref in cited["evidence"]]}
                result["actions"].append(decision)
                if budget.retries and action != "stop":
                    result.update(compound=True, findings=[result["retries"][0]["diagnosis"], finding])
                if review and action == "stop":
                    return finish("action_blocked", reason)
            if response and action == "clarify":
                result["question"] = question
                result["clarification" if review else "diagnosis"] = finding
                event.update({"kind": kind, **finding})
                return finish("needs_clarification", reason)
            result["diagnosis"] = finding
            event.update({"kind": kind, **finding})
            if response:
                if action in ("stop", "diagnose"):
                    return finish("action_blocked" if action == "stop" else "diagnosis_only", reason)
                if action == "retry":
                    budget.retries += 1
                    retry = {"sha": revision.sha, "diagnosis": finding}
                    result["retries"].append(retry)
                    try:
                        run = verifier.retry(budget)
                    except ValueError as exc:
                        retry["rejected"] = clean(str(exc))
                        return finish("action_blocked", str(exc))
                    retry["verification"] = run
                    names = check_logs(run, "retry1")
                    status, detail = action_policy.retry_outcome(run, target)
                    retry["outcome"] = status
                    if status != "investigate":
                        return finish(status, detail)
                    # Preserve the first finding, but do not use it to explain the new failure.
                    new_failure = detail
                    context.pop("confirmed", None)
                    context.pop("matched_evidence", None)
                    review = None
                    context["verification"]["logs"].extend(names)
                    history.append({"first_finding": finding, "logs": names,
                                    "feedback": "A different failure surfaced. Inspect and cite the retry log. "
                                                "Do not repeat the run. Diagnose this new failure independently."})
                    requested_patch = False
                    continue
            if (kind == "diagnose" and repair and not requested_patch and not attempts
                    and budget.model_calls < budget.max_model_calls and budget.remaining(reserve=True) > 0):
                requested_patch = True
                event["feedback"] = ("The diagnosis has supporting citations. If a safe fix is clear, return "
                                     "kind propose with the cause, citations and a unified diff for verification. "
                                     "You can inspect additional files or repeat diagnose to finish without a patch.")
                history.append({**finding, "feedback": event["feedback"]})
                continue
            if kind == "diagnose" or not repair:
                return finish("diagnosis_only", "Conclusion with source citations; repair unverified")
            patch, digest = candidate or _candidate(reply, seen_patches)
            if budget.reruns >= budget.max_reruns or not budget.remaining():
                return finish("budget_exhausted", "Verification budget exhausted")
            if ablation == "precheck":
                # This candidate remains untrusted. Only the external scorer may test it.
                result["unverified_proposal"] = patch
                return finish("proposed", "Independent assessment only, internal verification disabled")
            attempt = {"patch": patch, "sha256": digest, "diagnosis": finding}
            attempts.append(attempt)
            seen_patches.add(digest)
            budget.reruns += 1
            try:
                kwargs = {"source_lines": action_policy.cited_lines(cited, observations)} if response else {}
                outcome = verifier.run(patch, budget, **kwargs)
            except action_policy.MissingCitation as e:
                # The candidate never reached a check. Allow the same diff with better evidence.
                attempts.pop()
                seen_patches.remove(digest)
                budget.reruns -= 1
                decision.update(action="request_evidence", reason=str(e))
                raise
            except UnsupportedEdit as e:
                attempt["rejected"] = str(e)
                event["outcome"] = "recommendation_only"
                if response:
                    decision.update(action="diagnose", reason=str(e))
                return finish("diagnosis_only", str(e))
            except ValueError as e:
                attempt["rejected"] = str(e)
                event["outcome"] = "rejected"
                if response:
                    decision.update(action="reject", reason=clean(str(e)), attempt=len(attempts))
                if budget.reruns >= budget.max_reruns:
                    event["feedback"] = clean(str(e))[:600]
                    return finish("verification_failed", "No permitted candidate passed verification")
                raise
            attempt["verification"] = outcome
            if response:
                decision.update(action=outcome["action"], reason=outcome["reason"], attempt=len(attempts))
            candidate_logs = check_logs(outcome, f"candidate{len(attempts)}")
            conditions = outcome.get("conditions", {})
            if outcome["passed"]:
                if response and outcome["action"] == "recommend":
                    result["recommendation"] = action_policy.recommendation(
                        contract, attempt, finding["cause"], cited["evidence"])
                    if review:
                        result["recommendation"]["cause_verified"] = False
                    event["outcome"] = "recommendation"
                    return finish("recommendation", "Public checks passed in a copy. Developer review required")
                event["outcome"] = "verified"
                return finish("verified_repair")
            if (any(c["state"] == "unavailable" for c in outcome["checks"])
                    or ("unknown" in conditions.values() and "failed" not in conditions.values())):
                event["outcome"] = "unavailable"
                return finish("verification_unavailable", "Required candidate evidence could not be obtained")
            event["outcome"] = "failed"
            if budget.reruns >= budget.max_reruns:
                return finish("verification_failed", "No candidate met all required conditions")
            feedback = {"candidate": digest, "patch": patch, "outcome": "failed", "logs": candidate_logs,
                        "conditions": conditions}
            history.append({**finding, **feedback})
        except (ValueError, TypeError, Unavailable) as e:
            event["feedback"] = clean(str(e))[:600]
            if terminal:
                return finish("invalid_response", event["feedback"])
            history.append({"feedback": event["feedback"], "last_action": {
                k: reply[k] for k in ("kind", "tool", "args", "hypothesis", "expect", "cause", "evidence") if k in reply}})
    return finish("budget_exhausted", "Time, tokens or model-turn limit reached")
