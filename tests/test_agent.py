"""The known faults are injected here by the evaluator, never supplied to decide()."""

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ci_agent.diagnosis import decide
from ci_agent.github import run_evidence
from ci_agent.observations import observe, protected_hashes, read_json, write_json
from ci_agent.pilot import run_pilot, verify_ci


TEMPLATE = Path(__file__).resolve().parents[1] / "demo"


def example(tmp_path, *, address_fault=False, boundary_fault=False):
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project)
    host = "127.0.0.2" if address_fault else "127.0.0.1"
    write_json(project / "ci.json", {"service_host": host})
    source = project / "policy.py"
    # The demonstration branches may themselves carry one of these controlled faults.
    code = source.read_text().replace("amount < limit", "amount <= limit")
    assert code.count("return amount <= limit") == 1
    if boundary_fault:
        code = code.replace("return amount <= limit", "return amount < limit")
    source.write_text(code)
    return project


def test_healthy_requires_all_checks(tmp_path):
    evidence, decision, verification, _ = run_pilot(example(tmp_path), tmp_path / "out")
    assert decision["outcome"] == "healthy" and verification is None
    assert evidence["execution"]["exit_code"] == 0
    assert evidence["service"]["test_responses"] == [100, 100, 100]
    for invalid in ("missing", "duplicate", "skipped"):
        altered = copy.deepcopy(evidence)
        cases = altered["execution"]["tests"]
        if invalid == "missing":
            cases.pop()
        elif invalid == "duplicate":
            cases[0] = cases[1]
        else:
            cases[0]["status"] = "skipped"
        assert decide(altered)["outcome"] == "insufficient_evidence"


def test_address_repair_is_verified_in_copy(tmp_path):
    project = example(tmp_path, address_fault=True)
    before = protected_hashes(project)
    evidence, decision, verification, output = run_pilot(project, tmp_path / "out")
    assert evidence["execution"]["exit_code"] == 1 and evidence["service"]["test_responses"] == []
    assert (decision["category"], decision["outcome"]) == ("C3", "repair_ci")
    assert verification["confirmed"] and verification["candidate_exit_code"] == 0
    assert read_json(project / "ci.json")["service_host"] == "127.0.0.2"
    assert protected_hashes(project) == before
    assert (output / "repair.patch").is_file()
    changed_action = dict(decision["action"], file="demo/test_policy.py")
    with pytest.raises(ValueError, match="only permits"):
        verify_ci(project, changed_action, evidence, output)
    (project / "test_policy.py").write_text("def test_dummy(): pass\n")
    with pytest.raises(ValueError, match="project changed"):
        verify_ci(project, decision["action"], evidence, output)


def test_code_recommendation_works_when_evaluator_applies_it(tmp_path):
    project = example(tmp_path, boundary_fault=True)
    before = protected_hashes(project)
    evidence, decision, verification, output = run_pilot(project, tmp_path / "out")
    assert evidence["execution"]["exit_code"] == 1
    assert (decision["category"], decision["outcome"]) == ("C5", "recommend_code")
    assert verification is None and protected_hashes(project) == before
    assert decision["action"]["check"]["expected"] == [True, True, False]
    assert decide(read_json(output / "evidence.json")) == decision
    independent = tmp_path / "evaluator"
    shutil.copytree(project, independent / "demo")
    subprocess.run(["git", "apply", str(output / "recommendation.patch")], cwd=independent, check=True)
    retest = observe(independent / "demo", independent / "results")
    assert retest["execution"]["exit_code"] == 0
    assert retest["protected_after"]["test_policy.py"] == before["test_policy.py"]
    ambiguous = copy.deepcopy(evidence)
    ambiguous["contract"]["inclusive"] = None
    assert decide(ambiguous)["outcome"] == "clarify_requirement"


def test_second_fault_prevents_false_recovery(tmp_path):
    project = example(tmp_path, address_fault=True, boundary_fault=True)
    _, _, check, _ = run_pilot(project, tmp_path / "out")
    assert not check["confirmed"]
    assert check["candidate_outcome"] == "recommend_code"


def test_github_replay_checks_attempt_and_revision(monkeypatch):
    origin = {"repository": "owner/repo", "id": "42", "attempt": "2", "sha": "abc"}
    def fake_gh(*args):
        if args[0] == "api":
            return json.dumps({"head_sha": "abc", "run_attempt": 2})
        assert args[args.index("--name") + 1] == "ci-evidence-42-2"
        write_json(Path(args[args.index("--dir") + 1]) / "evidence.json", {"run": origin})
        return ""
    monkeypatch.setattr("ci_agent.github.gh", fake_gh)
    assert run_evidence("owner/repo", 42)["run"] == origin
    origin["sha"] = "other"
    with pytest.raises(ValueError, match="revision"):
        run_evidence("owner/repo", 42)
