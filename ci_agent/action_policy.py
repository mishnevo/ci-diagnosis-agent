"""Choose an admissible response from project obligations and observed facts, never a cause label."""
import difflib
import fnmatch

from .edit_scope import validate_constraints
from .open_sources import clean, relative


class MissingCitation(ValueError):
    """Request better evidence before spending a candidate attempt."""


def public(value):
    if isinstance(value, dict):
        return {key: public(item) for key, item in value.items()}
    if isinstance(value, list):
        return [public(item) for item in value]
    return clean(value) if isinstance(value, str) else value


def validate_response(spec):
    if (not isinstance(spec, dict) or set(spec) - {"requirement", "disputed", "application", "retry", "constraints"}
            or type(spec.get("disputed", False)) is not bool):
        raise ValueError("Unknown or invalid project response setting")
    text = spec.get("requirement")
    if not isinstance(text, str) or not text.strip() or len(text) > 1600:
        raise ValueError("Expected a nonempty project requirement")
    paths = spec.get("application", [])
    if not isinstance(paths, list) or len(paths) > 128 or any(not relative(path) for path in paths):
        raise ValueError("Expected application path patterns")
    validate_constraints(spec.get("constraints", []))
    if "retry" in spec:
        retry = spec["retry"]
        if (not isinstance(retry, dict) or set(retry) != {"allowed", "signal"}
                or type(retry["allowed"]) is not bool or not isinstance(retry["signal"], str)
                or not retry["signal"].strip() or len(retry["signal"]) > 480
                or retry["signal"].splitlines() != [retry["signal"]]):
            raise ValueError("A retry needs explicit permission and one exact signal line")


def is_application(response, path):
    return any(fnmatch.fnmatchcase(path, p) for p in response.get("application", []))


def _citations(finding, observations, tool, name):
    key = "name" if tool == "log" else "path"
    for ref in finding["evidence"]:
        obs = observations[ref["id"]]
        if obs["tool"] == tool and obs["args"].get(key) == name and "probe" not in obs:
            yield ref, obs


def choose(response, *, kind, target, original, finding, observations, budget, can_verify, new_failure=None):
    """Call only after reproducing the target and checking the model's citations."""
    if budget.retries and kind != "retry":
        refs = _citations(finding, observations, "log", "@retry1/" + target)
        if not new_failure or not any(new_failure in ref["quote"] for ref, _ in refs):
            raise MissingCitation("Cite the new assertion in the retry log before diagnosing another cause")
    if kind == "clarify":
        return "clarify", "The requirement needs a developer decision"
    if response.get("disputed"):
        return "stop", "The requirement is disputed. No repair or retry is authorised"
    retry = response.get("retry", {})
    signal = retry.get("signal")
    seen = signal in original.splitlines()
    if kind == "retry" or (seen and not budget.retries):
        if not retry.get("allowed"):
            return "stop", "The project does not permit a retry"
        if budget.retries or budget.reruns:
            return "stop", "Only one retry of the original revision is allowed, before any patch"
        if not budget.max_retries or not budget.remaining(reserve=True):
            return "stop", "No retry budget remains"
        if not can_verify:
            return "stop", "The retry lacks independent evidence of success"
        refs = _citations(finding, observations, "log", "@original/" + target)
        if not seen or not any("line" in r and r["quote"] == signal for r, _ in refs):
            return "stop", "No cited transient signal in the original target log"
        return "retry", "The reproduced failure includes the permitted retry signal"
    if not can_verify:
        return "diagnose", "Independent verification is unavailable"
    if budget.reruns >= budget.max_reruns or not budget.remaining(reserve=True):
        return "diagnose", "No verification budget remains"
    return "candidate", "Check the proposed change against the requirement and permitted paths"


def retry_outcome(run, target):
    """Reopen diagnosis only for a distinct, corroborated failure in the original test."""
    if run["passed"]:
        return "retry_succeeded", "The unchanged revision passed on its single retry"
    if any(c["state"] == "unavailable" for c in run["checks"]):
        return "verification_unavailable", "Could not execute all retry checks"
    current = next(c for c in run["checks"] if c["name"] == target["name"])
    assertion = current.get("new_failure", {})
    original_test = target.get("reproduction", {}).get("test")
    if assertion.get("state") == "passed" and original_test and assertion["test"] == original_test:
        return "investigate", assertion["signature"]
    states = run["conditions"].values()
    if ("unknown" in states and "failed" not in states) or assertion.get("state") == "unknown":
        return "verification_unavailable", "Retry evidence incomplete"
    return "retry_failed", "The unchanged revision did not pass. No further retry allowed"


def change_action(contract, paths):
    """Use paths actually changed by git apply, never paths claimed by the model."""
    paths = set(paths)
    app = {p for p in paths if is_application(contract.response, p)}
    if app:
        if len(paths) != 1:
            raise ValueError("Separate application recommendations from all other changes")
        return "recommend", "Application code requires developer review"
    if not paths or not paths <= contract.fields.keys():
        raise ValueError("Only declared configuration fields can be repaired automatically")
    return "verify", "Configuration edit within the operator's field policy"


def cited_lines(finding, observations):
    """Collect file lines actually cited, including unambiguous legacy quotes."""
    lines = {}
    for ref in finding["evidence"]:
        obs = observations[ref["id"]]
        if obs["tool"] != "file" or "probe" in obs:
            continue
        matches = []
        for row in obs["text"].splitlines():
            number, _, text = row.partition(": ")
            if number.isdigit() and ref["quote"] in text and ref.get("line", int(number)) == int(number):
                matches.append(int(number))
        if len(matches) == 1:
            lines.setdefault(obs["args"]["path"], set()).add(matches[0])
    return lines


def location(path, before, after, source_lines):
    """Locate a cited edit, excluding unchanged lines between separate hunks."""
    old, new = before.decode().splitlines(), after.decode().splitlines()
    start, end = 0, 0
    limit = min(len(old), len(new))
    while start < limit and old[start] == new[start]:
        start += 1
    while end < limit - start and old[-1-end] == new[-1-end]:
        end += 1
    if not old or old == new:
        raise ValueError("A code recommendation needs a substantive source change")
    if max(len(old), len(new)) - start - end > 2000:
        raise ValueError("Separate widely spaced code edits for developer review")
    diff = difflib.SequenceMatcher(None, old[start:len(old)-end], new[start:len(new)-end])
    for operation, i, j, _, _ in diff.get_opcodes():
        if operation != "equal":
            first = min(start + i + 1, len(old))
            last = max(first, start + j)
            if any(first <= n <= last for n in source_lines.get(path, ())):
                return {"file": path, "start": first, "end": last}
    raise MissingCitation("Cite the modified lines in a file observation to support a code recommendation")


def recommendation(contract, attempt, cause, evidence):
    outcome = attempt["verification"]
    return {**outcome["location"], "requirement": clean(contract.response["requirement"]),
            "cause": cause, "patch": attempt["patch"], "sha256": attempt["sha256"], "evidence": evidence,
            "checks": [c["name"] for c in outcome["checks"]], "conditions": outcome["conditions"],
            "verification": {"method": "Apply the proposed diff to a clean copy and repeat the contract checks",
                             "tests": [t for c in contract.checks for t in c.get("junit", {}).get("tests", [])]}}
