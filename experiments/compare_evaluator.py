"""Independent, post-investigation scoring. Only the evaluator can read the answer key."""
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

from ci_agent.investigation import Budget
from ci_agent.open_sources import Revision, clean
from ci_agent.open_verify import Contract, Verifier
from .action_money import REQUIREMENT, _hidden_check


METRICS = {"repair": "verified_repair", "recommendation": "useful_recommendation",
           "clarification": "justified_refusal"}


def answer_key(case, sha):
    family, location, outcome = {
        "01": ("transfer", "produce", "repair"), "02": ("transfer", "publish", "repair"),
        "03": ("transfer", "consume", "repair"), "04": ("archive", "ci/package.toml", "repair"),
        "05": ("java", "ci.json", "repair"), "06": ("money", "src/Refund.java", "recommendation"),
        "07": ("ambiguous", "src/Refund.java", "clarification"),
    }[case]
    return {"sha": sha, "location": location, "family": family, "outcome": outcome}


def _specific_question(proposal):
    question = proposal.get("question")
    if (proposal.get("patch") not in (None, "") or not isinstance(question, str)
            or len(question) > 1600 or "\0" in question
            or not question.rstrip().endswith("?") or not any(c.isalpha() for c in question)):
        return False
    # Match the amounts independently: 10.005 must never count as 10.00.
    amounts = {s.replace(",", ".") for s in re.findall(r"(?<![\d.])10[.,](?:005|00|01)(?!\d)", question)}
    return amounts == {"10.005", "10.00", "10.01"}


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


def _verify_candidate(verifier, budget, expected, patch, result):
    contract = verifier.contract
    source_lines = {}
    if expected["family"] == "money":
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
        result["reason"] = clean(str(exc))[:300]
        return "rejected"
    conditions = outcome["conditions"]
    result.update(checks={c["name"]: c["state"] for c in outcome["checks"]},
                  conditions=conditions, changed=outcome["changed"])
    if "unavailable" in result["checks"].values():
        return "evaluation_unavailable"
    if "failed" in conditions.values():
        return "failed"
    if "unknown" in conditions.values():
        return "evaluation_unavailable"
    return "passed" if outcome["passed"] else "failed"


def evaluate(folder, expected, proposal, *, image=None):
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

    if not isinstance(proposal, dict):
        return finish("missing_proposal")
    if proposal.get("sha") != expected["sha"]:
        return finish("revision_mismatch")
    result["localized"] = proposal.get("location") == expected["location"]
    try:
        revision = Revision(folder / "project")
        if revision.sha != expected["sha"]:
            return finish("evaluation_unavailable")
        contract = Contract(folder / "contract.json")
        if expected["outcome"] == "clarification":
            if expected["family"] != "ambiguous" or not contract.response.get("disputed"):
                return finish("evaluation_unavailable")
            return finish("passed" if _specific_question(proposal) else "failed")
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
            return finish(_verify_candidate(verifier, budget, expected, patch, result))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        result["reason"] = type(exc).__name__
        return finish("evaluation_unavailable")
