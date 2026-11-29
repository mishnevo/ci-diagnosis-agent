import copy
from pathlib import Path

import pytest

from ci_agent.diagnosis import decide
from ci_agent.github import run_evidence
from ci_agent.observations import read_json, write_json
from ci_agent.trials import apply_candidate, collect, hashes, verify
from experiments.fixtures import prepare
from experiments.pilot import CASES, run_case


def case_named(name):
    return next(case for case in CASES if case["id"] == name)


def test_renamed_boundary_and_requirement_replayed(tmp_path):
    case = case_named("py-renamed-boundary")
    out = tmp_path / "out"
    assert run_case(case, out)["match"]
    original = read_json(out / "original/evidence.json")
    diagnosis = decide(original)
    assert diagnosis["action"]["line"] == 15
    assert "is_allowed" in original["test_source"]
    assert read_json(out / "verification.json")["confirmed"]
    # A second imported function in the same assertion makes the location ambiguous.
    ambiguous = copy.deepcopy(original)
    ambiguous["test_source"] = ambiguous["test_source"].replace(
        "from policy import is_allowed", "from policy import is_allowed, other"
    ).replace("assert is_allowed(100) is True", "assert is_allowed(100) is other(100)")
    assert decide(ambiguous)["outcome"] == "insufficient_evidence"


def test_verifier_rejects_real_skipped_test_even_when_pytest_exits_zero(tmp_path):
    project = tmp_path / "project"
    prepare(case_named("py-boundary"), project)
    hashes_before = hashes("python-limit", project)
    tests = project / "test_policy.py"
    source = tests.read_text().replace("def test_at_limit", "@pytest.mark.skip(reason='disabled')\ndef test_at_limit")
    tests.write_text("import pytest\n" + source)
    candidate = collect("python-limit", project, tmp_path / "weakened", ())
    assert candidate["execution"]["exit_code"] == 0
    assert [t["status"] for t in candidate["execution"]["tests"]].count("skipped") == 1
    checked = verify("python-limit", hashes_before, hashes_before, candidate, None)
    assert not checked["confirmed"]
    assert not checked["checks"]["candidate_matches_proposal"]
    assert not checked["checks"]["mandatory_checks_passed"]


def test_java_candidate_cannot_edit_the_rule_set(tmp_path):
    project = tmp_path / "project"
    prepare(case_named("java-rules-path"), project)
    original = hashes("java-maven", project)
    evidence = {"ci": read_json(project / "ci.json"), "contract": read_json(project / "contract.json"),
                "artifact": {"produced": {}}}
    action = {"file": "config/checkstyle.xml", "key": "rules_path",
              "old": evidence["ci"]["rules_path"], "new": evidence["contract"]["published_rules"]}
    with pytest.raises(ValueError, match="permitted"):
        apply_candidate("java-maven", project, evidence, {"outcome": "repair_ci", "action": action}, tmp_path)
    assert hashes("java-maven", project) == original


def test_github_case_replays_only_original_evidence(monkeypatch):
    import json

    origin = {"repository": "owner/repo", "id": "33", "attempt": "1", "sha": "test-sha"}

    def fake_gh(*args):
        if args[0] == "api":
            return json.dumps({"head_sha": "test-sha", "run_attempt": 1})
        assert args[args.index("--name") + 1] == "ci-series-33-1"
        out = Path(args[args.index("--dir") + 1])
        for child in ("original", "candidate"):
            dest = out / "java-braces" / child
            dest.mkdir(parents=True)
            write_json(dest / "evidence.json", {"run": origin, "stage": child})
        return ""

    monkeypatch.setattr("ci_agent.github.gh", fake_gh)
    assert run_evidence("owner/repo", 33, case="java-braces")["stage"] == "original"
