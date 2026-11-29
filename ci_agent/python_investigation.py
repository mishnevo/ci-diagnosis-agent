"""Apply the common hypothesis selector to the existing limit-service project and verifier."""

import tempfile
from pathlib import Path

from .diagnosis import boundary_edit, decide, expected_probe, passes_contract, required_tests, tested_function
from .investigation import Fact, Probe, hypothesis, investigate
from .trials import apply_candidate, collect, fresh_copy, hashes, verify


PROBES = (Probe("tests", 1, ("boundary", "refused", "temporary", "other")),
          Probe("endpoint", 2, ("ready", "wrong_host", "other")),
          Probe("requirement", 0.4, ("inclusive", "exclusive", "unspecified")),
          Probe("comparison", 1.5, ("strict", "other")))
HYPOTHESES = (
    hypothesis("address", "C3", "service_host", {"tests": "refused", "endpoint": "wrong_host"}, ("tests", "endpoint")),
    hypothesis("temporary", "C4", "service", {"tests": "temporary", "endpoint": "ready"}, ("tests", "endpoint")),
    hypothesis("boundary", "C5", "application", {"tests": "boundary", "endpoint": "ready", "requirement": "inclusive",
               "comparison": "strict"}, ("tests", "endpoint", "requirement", "comparison")),
    hypothesis("requirement", "C5", "contract", {"tests": "boundary", "endpoint": "ready", "requirement": "unspecified"},
               ("tests", "endpoint", "requirement")),
)


def comparison_edits(record):
    target = tested_function(record)
    return {op: edit for op in ("<=", ">=") if (edit := boundary_edit(record["source"], target, op))}


def read_observation(record, key):
    service, spec = record["service"], record["contract"]
    if key == "endpoint":
        live = service["advertised_probe"] == expected_probe(record)
        if live and service["configured_probe"] == expected_probe(record):
            return Fact("ready", "HTTP probes")
        wrong = (live and record["ci"]["service_host"] != service["advertised_host"]
                 and service["configured_probe"].get("error") == "ConnectionRefusedError")
        return Fact("wrong_host" if wrong else "other", "ci.json + HTTP probes")
    if key == "requirement":
        value = spec.get("inclusive")
        return Fact({True: "inclusive", False: "exclusive", None: "unspecified"}[value], "contract.json#/inclusive")
    if key == "comparison":
        return Fact("strict" if comparison_edits(record) else "other", "test_policy.py → policy.py")
    if key != "tests":
        raise ValueError("Unknown Python observation")
    tests = required_tests(record)
    if tests is None or record["execution"]["exit_code"] != 1:
        return Fact(None, "tests.xml", "Incomplete report or an unsupported pytest exit")
    failed = [t for t in tests.values() if t["status"] != "passed"]
    if not service["test_responses"] and len(failed) == 3 and all("ConnectionRefusedError" in t["message"] for t in failed):
        pattern = "refused"
    elif (len(failed) == 1 and failed[0] == tests["at"] and "assert False is True" in failed[0]["message"]
          and service["test_responses"] == [spec["limit"]] * 3):
        pattern = "boundary"
    elif (len(service.get("test_http_statuses", [])) == 3 and set(service["test_http_statuses"]) == {200, 503}
          and len(failed) == service["test_http_statuses"].count(503)
          and all("Limit service returned HTTP 503" in t["message"] for t in failed)):
        pattern = "temporary"
    else:
        pattern = "other"
    return Fact(pattern, "tests.xml + HTTP request history")


def permitted_decision(record, finding, adviser, budget):
    diagnosis = finding["diagnosis"]
    if not diagnosis:
        return None
    standard = next((h for h in HYPOTHESES if h.location == diagnosis["location"] and h.category == diagnosis["category"]), None)
    if not standard or not all(finding["observations"].get(q, {}).get("value") in standard.predictions[q] for q in standard.required):
        return None
    if standard.location != "application":
        legacy = decide(record)
        if legacy["outcome"] in {"repair_ci", "retry_once", "clarify_requirement"} and legacy["category"] == standard.category:
            return legacy
        return None
    edits = comparison_edits(record)
    if not edits:
        return None
    edit = next(iter(edits.values()))
    if adviser:
        request = {"expression": edit["original"], "file": edit["file"], "line": edit["line"],
                   "inclusive": record["contract"]["inclusive"], "observations": finding["observations"]}
        reply, event = adviser.ask("comparison", request, budget)
        op = reply.get("operator")
        event["operator_decision"] = "abstained" if op is None else "rejected"
        finding["trace"].append({"provider": event})
        if not isinstance(op, str) or op not in edits:
            return None
        event["operator_decision"] = op
        edit = edits[op]
    return {"outcome": "recommend_code", "category": "C5", "reason": "The tested function excludes an inclusive boundary.",
            "action": edit, "proposal_source": "model" if adviser else "profile"}


def run_python_project(project, out, budget, policy, adviser=None, *, statuses=()):
    profile, history = "python-limit", []
    original = hashes(profile, project)
    statuses = iter(statuses)
    seen = set()
    with tempfile.TemporaryDirectory(prefix="ci-investigation-") as tmp:
        copy = Path(tmp) / "project"
        fresh_copy(profile, project, copy)
        pending = None
        while True:
            attempt = len(history) + 1
            dest = out / f"attempt-{attempt}"
            if budget.remaining() <= 0:
                status = "budget_exhausted"
                break
            record = collect(profile, copy, dest, statuses, timeout=min(45, budget.remaining()))
            step = {"attempt": attempt, "execution_exit": record["execution"]["exit_code"],
                    "evidence_file": str(dest.relative_to(out) / "evidence.json")}
            history.append(step)
            if pending:
                before, expected, changed = pending
                verdict = verify(profile, before, expected, record, changed)
                verdict["checks"]["original_project_unchanged"] = hashes(profile, project) == original
                verdict["confirmed"] = all(verdict["checks"].values())
                step["verification"] = verdict
                if verdict["confirmed"]:
                    status = "verified_repair"
                    break
                if not all(ok for k, ok in verdict["checks"].items() if k != "mandatory_checks_passed"):
                    status = "verification_rejected"
                    break
            if record["input_before"] != record["input_after"]:
                status = "inputs_changed"
                break
            if passes_contract(record):
                status = "healthy" if pending is None else "verification_rejected"
                break
            finding = investigate(context={"profile": profile, "run": record["run"], "attempt": attempt,
                                  "inputs": record["input_before"], "symptom": "pytest failed"},
                                  probes=PROBES, initial=HYPOTHESES, read=lambda q: read_observation(record, q),
                                  budget=budget, policy=policy, adviser=adviser, reserve=True)
            step["investigation"] = finding
            decision = permitted_decision(record, finding, adviser, budget)
            if not decision:
                status = "diagnosed_only" if finding["diagnosis"] else finding["status"]
                break
            step["decision"] = decision
            if decision["outcome"] == "clarify_requirement":
                status = "clarify_requirement"
                break
            action = decision["action"]
            key = (decision["outcome"], action.get("file"), action.get("key"), action.get("replacement"))
            if key in seen:
                status = "no_new_candidate"
                break
            if budget.reruns >= budget.max_reruns or budget.remaining() <= 0:
                status = "verification_budget_exhausted"
                break
            seen.add(key)
            before = record["input_after"]
            changed = apply_candidate(profile, copy, record, decision, dest)
            pending = before, hashes(profile, copy), changed
            budget.reruns += 1
    return {"profile": profile, "status": status, "rounds": history, "usage": budget.usage()}
