"""A JUnit outcome can confirm a prediction, not identify a code defect.

This layer never changes the planner's facts, scores or stop decision. It
only constrains what an investigator may claim after a public test result.
"""
from . import action_policy
from .localization import validate_localization

MAX_SOURCE_READS = 2


def outcomes_only(version, graph):
    return bool(version.required) and all(graph.operations[q]["op"] == "passed" for q in version.required)


def exhausted_basis(result, graph, target, disputed):
    """Only use a witnessed failed target, not a skip, outage or a voluntary stop."""
    if result.get("planner_stop") not in ("catalogue_exhausted", "indistinguishable_tests"):
        return None
    if not disputed and (len(result["open"]) < 2 or
                         any(op["op"] != "passed" for op in graph.operations.values())):
        return None
    return _failed_target(result, graph, target)


def matched_basis(result, graph, target, required):
    """Keep the plan's witnesses and also require the actual reproduced failure.

    The selector can resolve a version using only a passing sibling. A target
    used only to eliminate a competitor is valid evidence, but must be cited
    too. Never fetch an extra probe outside the trace or alter the saved plan.
    """
    failure = _failed_target(result, graph, target)
    if not failure:
        return None
    if any(entry["id"] == failure[0]["id"] for entry in required):
        return required
    return [*required, *failure]


def _failed_target(result, graph, target):
    reproduction = target.get("reproduction", {})
    test = reproduction.get("test")
    if reproduction.get("state") != "passed" or not test:
        return None
    for key, ref in result["references"].items():
        op, obs = graph.operations[key], result["observations"][ref]
        source = graph.sources[op["source"]]
        # Both imported and generated cases name the attachment after the
        # check. Source aliases may differ, and a report can contain many tests.
        if (op["op"] == "passed" and op["item"] == test
                and source["kind"] == "junit" and source["name"] == target["name"] + ".xml"
                and obs["complete"] and obs["fact"]["value"] == "no"):
            return [{"id": ref, "line": 1, "quote": obs["text"].removeprefix("1: ")}]
    return None


def review_context(evidence, *, terminal, comparison=False):
    # In a comparison, question wording comes only from the shared B/C/D system prompt.
    if terminal:
        instruction = "The public requirement is disputed. This is the final turn. Only clarify or stop. "
        if not comparison:
            instruction += ("Ask which of the two concrete outcomes should hold for the observed input. "
                            "Include the input and BOTH alternatives in the question. ")
        instruction += "Do not choose a policy, request a tool or propose an edit."
    else:
        instruction = (
            "The observed test results do not prove a cause. Inspect the source of the failing revision "
            "before making a claim. Only file inspections are available, at most two. Name the source file "
            "explicitly as location. Cite an actual numbered line in that file as well as every listed test "
            "observation. Explain how the line accounts for the observed failure, or stop."
        )
        if not comparison:
            instruction += " If the requirement is disputed, ask which concrete outcome should hold instead of editing."
    return {"evidence": evidence, "clarification_only": terminal, "instruction": instruction}


def enable_retry_log(review, response, target, logs, budget):
    """Permit evidence for the existing retry policy, never authorise a retry here."""
    retry = response.get("retry", {})
    name = "@original/" + target
    if (not review["clarification_only"] and not response.get("disputed") and budget.max_retries
            and retry.get("allowed") and retry["signal"] in logs[name].splitlines()):
        review["retry_log"] = name
        review["instruction"] = (
            "For a transient failure you may instead inspect retry_log via log and cite the exact "
            "signal line plus all listed test observations to request retry. At most two reads total. "
            "Do not propose a patch for a transient failure."
        )


def grounded(reply, cited, observations, comparison):
    """Require an explicit file claim supported independently of the test profile."""
    location = reply.get("location")
    explicit = {"evidence": [ref for ref in cited["evidence"]
                             if "line" in ref and "[redacted]" not in ref["quote"]]}
    if not isinstance(location, str) or location not in action_policy.cited_lines(explicit, observations):
        raise ValueError("Name the source file as location and cite a numbered line from its file inspection")
    if comparison is not None:
        details = validate_localization(reply, comparison)
    else:
        details = {"location": location}
    return {**cited, **details, "basis": "test_and_source", "cause_verified": False}


def validate_non_edit(reply):
    fields = {"kind", "location", "localization", "cause", "evidence"}
    if reply["kind"] == "clarify":
        fields.add("question")
    if set(reply) - fields:
        raise ValueError("Do not combine a non-edit action with any other action")


def non_edit(reply, cited, comparison):
    validate_non_edit(reply)
    question = reply["kind"] == "clarify"
    details = validate_localization(reply, comparison) if comparison is not None else {}
    return {**cited, **details, "basis": "disputed_requirement" if question else "retry_signal",
            "cause_verified": False}
