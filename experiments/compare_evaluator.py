"""Independent, post-investigation scoring. Only the evaluator can read the answer key."""
import hashlib
import subprocess
import tempfile
from pathlib import Path

from ci_agent.investigation import Budget
from ci_agent.open_sources import Revision, clean
from ci_agent.open_verify import Contract, Verifier
from . import external_assessment, refund_question
from .action_money import DISPUTED, REQUIREMENT, _hidden_check


METRICS = {"repair": "verified_repair", "recommendation": "useful_recommendation",
           "clarification": "justified_refusal"}


def answer_key(case, sha):
    # Only the transfer fixtures have stage labels. A JUnit name is not a CI stage.
    family, stage, file, symbol, outcome = {
        "01": ("transfer", "produce", "ci.json", "build_name", "repair"),
        "02": ("transfer", "publish", "ci.json", "publish_name", "repair"),
        "03": ("transfer", "consume", "ci.json", "consume_name", "repair"),
        "04": ("archive", None, "ci/package.toml", "format", "repair"),
        "05": ("java", None, "ci.json", "release", "repair"),
        "06": ("money", None, "src/Refund.java", "settle", "recommendation"),
        "07": ("ambiguous", None, "src/Refund.java", "settle", "clarification"),
    }[case]
    return {"sha": sha, "location": stage or file, "family": family, "outcome": outcome,
            "localization": {"stage": stage, "file": file, "symbol": symbol}}


def localization_scores(expected, proposal, packet):
    """Score only explicit claims. Never infer a diagnosis from an edit, free text or a successful check."""
    location = proposal.get("location")
    metadata = proposal.get("localization")
    details = metadata.copy() if isinstance(metadata, dict) else {}
    # A legacy answer identifies exactly one dimension. Do not guess if IDs overlap.
    kinds = [key for key in ("stage", "file") if location in packet.get(key + "s", ())]
    if len(kinds) == 1:
        details.setdefault(kinds[0], location)
    scores = {}
    for key, target in expected["localization"].items():
        if target is None:
            scores[key] = "not_applicable"
        elif key not in details:
            scores[key] = "missing"
        else:
            scores[key] = "match" if details[key] == target else "mismatch"
    return scores


def _question_text(proposal):
    question = proposal.get("question")
    if (proposal.get("patch") not in (None, "") or not isinstance(question, str)
            or len(question) > 1600 or "\0" in question
            or not question.rstrip().endswith("?") or not any(c.isalpha() for c in question)):
        return ""
    return question


def _specific_question(proposal, terms=None):
    question = _question_text(proposal)
    if terms is not None:
        return bool(question and terms) and external_assessment.question_matches(question, terms)
    return refund_question.assess(question)["passed"]


def _baseline(verifier, budget, result):
    rows = verifier.run(None, budget)["checks"]
    result["baseline"] = {c["name"]: c["state"] for c in rows}
    if any(c["state"] == "unavailable" for c in rows):
        return "evaluation_unavailable"
    target = next(c for c in rows if c["name"] == verifier.contract.target)
    if target["state"] != "failed" or not target.get("matches_failure"):
        return "not_reproduced"
    spec = next(c for c in verifier.contract.checks if c["name"] == verifier.contract.target)
    if "junit" in spec:
        reproduction = target.get("reproduction", {}).get("state", "unknown")
        if reproduction == "unknown":
            return "evaluation_unavailable"
        if reproduction != "passed":
            return "not_reproduced"
    return None


def _verify_candidate(verifier, budget, expected, patch, result, investigation):
    contract = verifier.contract
    source_lines = {}
    external = expected["family"] == "external"
    if external:
        external_assessment.attach_checks(contract, expected)
        if expected["outcome"] == "recommendation":
            source_lines = external_assessment.recommendation_lines(verifier.revision, contract, investigation)
    elif expected["family"] == "money":
        # The evaluator has its own source snapshot. It assesses the proposed change
        # independently of the strategy's claimed location and citation protocol.
        for path in verifier.revision.entries:
            if contract.permits(path):
                source_lines[path] = range(1, len(verifier.revision.file(path).splitlines()) + 1)
        contract.checks.extend([
            _hidden_check("extra_ties", [("12.345", "12.35"), ("1.995", "2.00"), ("7.025", "7.03")]),
            _hidden_check("extra_normal", [("3.1249", "3.12"), ("3.1251", "3.13"), ("0", "0.00")]),
        ])
    try:
        outcome = verifier.run(patch, budget, source_lines=source_lines)
    except ValueError as exc:
        result["reason"] = "Candidate rejected by the verifier" if external else clean(str(exc))[:300]
        return "rejected"
    conditions = outcome["conditions"]
    result.update(checks={c["name"]: c["state"] for c in outcome["checks"]},
                  conditions=conditions, changed=outcome["changed"])
    if external:
        action = "recommend" if expected["outcome"] == "recommendation" else "verify"
        if outcome.get("action") != action:
            return "rejected"
    if "unavailable" in result["checks"].values():
        return "evaluation_unavailable"
    if "failed" in conditions.values():
        return "failed"
    if "unknown" in conditions.values():
        return "evaluation_unavailable"
    return "passed" if outcome["passed"] else "failed"


def evaluate(folder, expected, proposal, *, image=None, packet=None, investigation=None):
    """Score only the final answer against a fresh snapshot of the trusted fixture.

    A wrong location and a working patch can coexist. An unavailable evaluator
    leaves the applicable action metric unscored rather than crediting a failure.
    """
    metric = METRICS[expected["outcome"]]
    result = dict.fromkeys(METRICS.values())
    result.update(localized=False, baseline={}, checks={}, conditions={}, sha=expected["sha"])

    def finish(status):
        available = status not in {"not_reproduced", "evaluation_unavailable"}
        result.update(status=status, available=available, passed=status == "passed" if available else None)
        result[metric] = result["passed"] if available else None
        return result

    external = expected["family"] == "external"
    if external and packet:
        loc = expected["localization"]
        if (packet.get("sha", expected["sha"]) != expected["sha"]
                or any(loc[key] is not None and key + "s" in packet and loc[key] not in packet[key + "s"]
                       for key in ("stage", "file"))):
            result["localized"] = None
            return finish("evaluation_unavailable")
    if not isinstance(proposal, dict):
        return finish("missing_proposal")
    if proposal.get("sha") != expected["sha"]:
        return finish("revision_mismatch")
    result["localized"] = proposal.get("location") == expected["location"]
    if "localization" in expected:
        result["localization"] = localization_scores(expected, proposal, packet or {})
    try:
        revision = Revision(folder / "project")
        if revision.sha != expected["sha"]:
            return finish("evaluation_unavailable")
        contract = Contract(folder / "contract.json")
        if external and (not contract.response.get("requirement")
                         or bool(contract.response.get("disputed")) != (expected["outcome"] == "clarification")):
            return finish("evaluation_unavailable")
        if expected["outcome"] == "clarification":
            if expected["family"] not in ("ambiguous", "external") or not contract.response.get("disputed"):
                return finish("evaluation_unavailable")
            if external:
                if not expected.get("required_terms"):
                    return finish("evaluation_unavailable")
                passed = _specific_question(proposal, expected["required_terms"])
            else:
                if contract.response.get("requirement") != DISPUTED:
                    return finish("evaluation_unavailable")
                result["question_score"] = refund_question.assess(_question_text(proposal), revision=revision)
                passed = result["question_score"]["passed"]
            return finish("passed" if passed else "failed")
        patch = proposal.get("patch")
        if not isinstance(patch, str) or not patch.strip():
            return finish("missing_proposal")
        if proposal.get("question") or len(patch) > 48000 or "\0" in patch:
            return finish("rejected")
        if contract.response.get("disputed") or contract.recommendation_only:
            return finish("evaluation_unavailable")
        if expected["family"] == "money" and contract.response.get("requirement") != REQUIREMENT:
            return finish("evaluation_unavailable")
        patch = patch.rstrip("\n") + "\n"
        try:
            raw = patch.encode()
        except UnicodeEncodeError:
            return finish("rejected")
        if len(raw) > 48000:
            return finish("rejected")
        result["patch_sha256"] = hashlib.sha256(raw).hexdigest()
        budget = Budget()
        with tempfile.TemporaryDirectory(prefix="ci-external-review-") as work:
            verifier = Verifier(revision, contract, Path(work) / "snapshot", image)
            error = _baseline(verifier, budget, result)
            if error:
                return finish(error)
            return finish(_verify_candidate(verifier, budget, expected, patch, result, investigation))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        result["reason"] = type(exc).__name__
        return finish("evaluation_unavailable")
