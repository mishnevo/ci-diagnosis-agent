"""Run and verify one supported project in clean copies, without access to the experiment catalogue."""

import hashlib
import shutil
import tempfile
import time
from difflib import unified_diff
from pathlib import Path

from . import maven
from .diagnosis import decide, passes_contract
from .observations import PROTECTED, observe as observe_python, read_json, write_json


PROFILES = ("python-limit", "java-maven")


def inputs(profile, project):
    if profile == "python-limit":
        return [project / name for name in (*PROTECTED, "ci.json")]
    if profile != "java-maven":
        raise ValueError(f"Unknown profile: {profile}")
    return ([project / name for name in ("ci.json", "contract.json", "pom.xml")]
            + sorted(p for sub in ("src", "config") for p in (project / sub).rglob("*") if p.is_file()))


def hashes(profile, project):
    return {p.relative_to(project).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs(profile, project)}


def fresh_copy(profile, project, destination):
    destination.mkdir()
    for path in inputs(profile, project):
        dst = destination / path.relative_to(project)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)


def collect(profile, project, out, statuses, *, timeout=45):
    out.mkdir(parents=True)
    before = hashes(profile, project)
    evidence = (observe_python(project, out, status_sequence=statuses, timeout=timeout) if profile == "python-limit"
                else maven.observe(project, out))
    evidence["input_before"] = before
    evidence["input_after"] = hashes(profile, project)
    write_json(out / "evidence.json", evidence)
    return evidence


def apply_candidate(profile, project, evidence, decision, out):
    outcome, action = decision["outcome"], decision["action"]
    if outcome == "retry_once":
        return None
    if outcome == "repair_ci":
        path = project / "ci.json"
        cfg = read_json(path)
        if profile == "python-limit":
            allowed = {"service_host": evidence["service"]["advertised_host"]}
        else:
            spec = evidence["contract"]
            produced = [p for p, rel in evidence["artifact"]["produced"].items() if rel == spec["release"]]
            allowed = {"rules_path": spec["published_rules"], "release": spec["release"]}
            if len(produced) == 1:
                allowed["artifact_path"] = produced[0]
        key = action["key"]
        expected_name = "demo/ci.json" if profile == "python-limit" else "ci.json"
        if (action["file"] != expected_name or key not in allowed or cfg != evidence["ci"]
                or cfg[key] != action["old"] or action["new"] != allowed[key] or cfg[key] == action["new"]):
            raise ValueError("CI action is outside the permitted configuration change")
        old = path.read_text(encoding="utf-8")
        write_json(path, {**cfg, key: action["new"]})
    elif outcome == "recommend_code":
        source = "policy.py" if profile == "python-limit" else evidence["contract"]["source"]
        expected_name = "demo/policy.py" if profile == "python-limit" else source
        if action["file"] != expected_name or (profile == "java-maven" and
               (not source.startswith("src/main/java/") or not source.endswith(".java"))):
            raise ValueError("Recommendation must target application source")
        path = maven.local_path(project, source)
        old = path.read_text(encoding="utf-8")
        lines = old.splitlines(keepends=True)
        index = action["line"] - 1
        part = action["original"]
        if not part or not 0 <= index < len(lines) or lines[index].count(part) != 1:
            raise ValueError("The source at the reported location does not match the recommendation")
        lines[index] = lines[index].replace(part, action["replacement"], 1)
        path.write_text("".join(lines), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported action: {outcome}")
    name = path.relative_to(project).as_posix()
    new = path.read_text(encoding="utf-8")
    patch = unified_diff(old.splitlines(True), new.splitlines(True), fromfile="a/" + name, tofile="b/" + name)
    (out / "proposal.patch").write_text("".join(patch), encoding="utf-8")
    return name


def verify(profile, original, expected, candidate, changed):
    before, after = candidate["input_before"], candidate["input_after"]
    differences = {name for name in original.keys() | expected.keys() if original.get(name) != expected.get(name)}
    checks = {
        "only_proposed_file_changed": differences == ({changed} if changed else set()),
        "candidate_matches_proposal": before == expected,
        "inputs_unchanged_during_checks": before == after,
        "mandatory_checks_passed": bool(passes_contract(candidate) if profile == "python-limit" else maven.checks_pass(candidate)),
    }
    return {"confirmed": all(checks.values()), "checks": checks, "candidate_exit": candidate["execution"]["exit_code"],
            "candidate_outcome": decide(candidate)["outcome"]}


def run_trial(profile, project, out, *, status_sequence=()):
    """Store original evidence and at most one verification. Return both stages separately."""
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new or empty evidence directory")
    start = time.monotonic()
    statuses = iter(status_sequence)
    with tempfile.TemporaryDirectory(prefix="ci-trial-") as scratch:
        tmp = Path(scratch)
        fresh_copy(profile, project, tmp / "initial")
        initial = collect(profile, tmp / "initial", out / "original", statuses)
        decision = decide(initial)
        write_json(out / "diagnosis.json", decision)
        verification = None
        if decision["outcome"] in {"repair_ci", "recommend_code", "retry_once"}:
            copy = tmp / "candidate"
            fresh_copy(profile, project, copy)
            if hashes(profile, copy) != initial["input_before"]:
                raise ValueError("Project inputs changed since the first observation")
            changed = apply_candidate(profile, copy, initial, decision, out)
            expected = hashes(profile, copy)
            evidence = collect(profile, copy, out / "candidate", statuses)
            write_json(out / "candidate" / "diagnosis.json", decide(evidence))
            verification = verify(profile, initial["input_before"], expected, evidence, changed)
            verification["seconds"] = evidence["execution"]["seconds"]
            write_json(out / "verification.json", verification)
    return {"decision": decision, "verification": verification, "original_exit": initial["execution"]["exit_code"],
            "original_seconds": initial["execution"]["seconds"], "seconds": round(time.monotonic() - start, 3)}
