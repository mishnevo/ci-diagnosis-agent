"""Private reference data. Load only after every strategy has submitted its answer."""
import json
import re
from pathlib import Path

from ci_agent import action_policy
from ci_agent.check_evidence import _read, validate_evidence
from ci_agent.open_sources import MAX_TEXT, observe, relative
from ci_agent.open_verify import _unique, _validate_control


def _text(value, size=512):
    return isinstance(value, str) and 0 < len(value) <= size and value == value.strip() and value.isprintable()


def _commit(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40}", value)


def _check(spec):
    """Private checks follow the public verifier's evidence rules and run in its sandbox."""
    if (not isinstance(spec, dict) or set(spec) - {"name", "argv", "success", "failure", "junit", "artifact", "control"}
            or not _text(spec.get("name")) or not _text(spec.get("success"), 4096)
            or not isinstance(spec.get("failure", ""), str)
            or not isinstance(spec.get("argv"), list) or not spec["argv"]
            or not all(isinstance(arg, str) and arg and "\0" not in arg for arg in spec["argv"])
            or not {"junit", "artifact"}.intersection(spec)):
        raise ValueError("An independent check needs a command, success marker and verifiable evidence")
    validate_evidence(spec)
    if "control" in spec:
        _validate_control(spec, [])


def _assessment(row):
    required = {"sha", "outcome", "location", "localization"}
    if (not isinstance(row, dict) or not required <= row.keys()
            or row.keys() - required - {"hidden_checks", "fix_sha", "required_terms"}
            or not _commit(row["sha"]) or row["outcome"] not in ("repair", "recommendation", "clarification")
            or ("fix_sha" in row and (not _commit(row["fix_sha"]) or row["fix_sha"] == row["sha"]))):
        raise ValueError("Invalid reference assessment")
    loc = row["localization"]
    if (not isinstance(loc, dict) or set(loc) != {"stage", "file", "symbol"}
            or any(v is not None and not _text(v, 256 if k == "symbol" else 512) for k, v in loc.items())
            or not _text(row["location"]) or row["location"] not in (loc["file"], loc["stage"])):
        raise ValueError("Invalid reference localization")
    if loc["file"] is not None:
        relative(loc["file"])

    checks = row.get("hidden_checks", [])
    if not isinstance(checks, list) or len(checks) > 24:
        raise ValueError("Expected up to 24 private checks")
    for spec in checks:
        _check(spec)
    if len({spec["name"] for spec in checks}) != len(checks):
        raise ValueError("Duplicate private check name")

    if row["outcome"] == "clarification":
        terms = row.get("required_terms")
        if (checks or not isinstance(terms, list) or not 2 <= len(terms) <= 16
                or not all(_text(t, 160) for t in terms) or len(set(t.casefold() for t in terms)) != len(terms)):
            raise ValueError("A clarification requires distinct reference terms and no hidden execution")
    elif "required_terms" in row:
        raise ValueError("Only a clarification may specify required terms")
    # Retain neither the fixing revision nor a callable reference to its code.
    return {"family": "external", **{k: v for k, v in row.items() if k != "fix_sha"}}


def load_assessments(path: Path, case_ids: list[str]) -> dict[str, dict]:
    """Read one bounded, disjoint operator file. Never print its contents on errors."""
    path = Path(path)
    try:
        data = json.loads(_read(path.parent, path.name, MAX_TEXT).decode("utf-8"), object_pairs_hook=_unique)
        if (not isinstance(data, dict) or set(data) != {"version", "cases"}
                or type(data["version"]) is not int or data["version"] != 1
                or not isinstance(data["cases"], dict) or not case_ids
                or any(not _text(k) for k in case_ids) or len(set(case_ids)) != len(case_ids)
                or set(data["cases"]) != set(case_ids)):
            raise ValueError("Case set mismatch")
        return {key: _assessment(data["cases"][key]) for key in case_ids}
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        raise ValueError("Invalid private assessments or case set mismatch") from None


def question_matches(question, terms):
    """Lexical rubric only. A reviewer still needs to assess the meaning of the question."""
    return all(re.search(r"(?<!\w)" + re.escape(term.casefold()) + r"(?!\w)", question.casefold())
               for term in terms)


def attach_checks(contract, expected):
    """Called after baseline reproduction, on the evaluator's private Contract only."""
    public = {spec["name"] for spec in contract.checks}
    checks = expected.get("hidden_checks", [])
    if len(contract.checks) + len(checks) > 24:
        raise ValueError("Too many combined verification checks")
    for index, spec in enumerate(checks, 1):
        alias = f"private_{index}"
        if alias in public or spec["name"] in public:
            raise ValueError("Ambiguous assessment check name")
        if "control" in spec:
            _validate_control(spec, contract.protected)
        contract.checks.append({**spec, "name": alias})


def recommendation_lines(revision, contract, investigation):
    """Check cited file lines against Git. A one-shot diff has no interactive file tool."""
    if (not investigation or investigation.get("mode") != "open" or investigation.get("ablation") == "precheck"):
        # As in the original comparison, allow the evaluator to inspect the preimage
        # of an unverified diff. File size bounds the line count without reading every blob.
        return {path: range(1, entry[1] + 1) for path, entry in revision.entries.items()
                if contract.permits(path) and action_policy.is_application(contract.response, path)}
    if investigation.get("status") != "recommendation":
        return {}
    finding = investigation.get("recommendation", {})
    observations = investigation.get("observations", {})
    try:
        for ref in finding["evidence"]:
            obs = observations[ref["id"]]
            if obs["tool"] == "file" and "probe" not in obs:
                if observe(revision, None, "file", obs["args"]) != obs["text"]:
                    return {}
        return action_policy.cited_lines(finding, observations)
    except (ValueError, KeyError, TypeError):
        return {}
