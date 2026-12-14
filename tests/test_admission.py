"""No holdout inputs, shell checks or network requests in these synthetic unit tests."""
import json
import subprocess

import pytest

from experiments import admission as gate
from experiments.admission_sources import bench_commit, files
from experiments.open_transfer import _git


def save(path, obj):
    path.write_text(json.dumps(obj))


@pytest.fixture
def study(tmp_path, monkeypatch):
    bench = tmp_path / "bench" / "sample"
    (bench / "input").mkdir(parents=True)
    (bench / "solution").mkdir()
    (tmp_path / "historic").mkdir()
    (bench / "input/a.json").write_text('{"limit": 1, "other": true}')
    (bench / "solution/a.json").write_text('{"limit": 2, "other": true}')
    (bench / "check.py").write_text("print('public')")
    (bench / "hidden.py").write_text("print('private')")
    case = dict(id="sample", category="C1", family="sample", path="a.json", symbol="limit",
                diagnosis="capacity", action="raise", scope="unit", requirement="capacity for two",
                local_failure="out of room", outcome="repair", field=["limit"], hidden_failure="out of room")
    save(bench / "case.json", case)
    save(tmp_path / "index.json", {"projects": {"sample": "example"}, "development": []})
    monkeypatch.setitem(gate.PLAN, "source", {"bench": 1, "historical": 0})
    monkeypatch.setitem(gate.PLAN, "category", {"C1": 1})

    def check(root, spec, timeout):
        assert {p.name for p in root.iterdir()} == {"a.json"}
        assert spec["argv"][:3] == ["/usr/bin/python3", "-I", "-c"]
        ok = json.loads((root / "a.json").read_text())["limit"] == 2
        (root / "leftover").touch()  # The next check must receive another fresh copy.
        return result(ok)

    monkeypatch.setattr(gate, "run_check", check)
    return bench


def result(ok, text="out of room"):
    return {"state": "passed" if ok else "failed", "exit": int(not ok),
            "output": gate.PASS if ok else text, "matches_failure": not ok and "out of room" in text}


def test_lock_separates_incident_identity_from_operator_checks(tmp_path, study, monkeypatch):
    report, manifest = gate.admit(tmp_path)
    assert report["ready"] and not report["agent_evaluated"]
    assert report["version"] == 2 and report["environment"]["python"]
    assert len(report["results"][0]["checks"]) == 4
    lock = report["lock_sha256"]
    assert gate.admit(tmp_path, lock) == (report, manifest)
    assert "diagnosis" not in json.dumps(manifest)
    project = tmp_path / "git"
    project.mkdir()
    assert bench_commit(files(study / "input"), project) == manifest["main"][0]["sha"]
    assert subprocess.check_output(["git", "show", "HEAD:a.json"], cwd=project) == (study / "input/a.json").read_bytes()
    (study / "hidden.py").write_text("print('other check')")
    assert gate.admit(tmp_path)[0]["lock_sha256"] != lock
    monkeypatch.setattr(gate, "run_check", lambda *_: pytest.fail("ran a check before validating the lock"))
    with pytest.raises(ValueError, match="lock mismatch"):
        gate.admit(tmp_path, lock)


def test_lock_pins_protocol_but_not_host_metadata(tmp_path, study, monkeypatch):
    baseline, _ = gate.admit(tmp_path)
    monkeypatch.setattr(gate, "_environment", lambda: {"python": "another version"})
    replay, _ = gate.admit(tmp_path, baseline["lock_sha256"])
    assert replay["environment"] != baseline["environment"]
    assert replay["lock_sha256"] == baseline["lock_sha256"]
    monkeypatch.setattr(gate, "PROTOCOL_VERSION", 1)
    previous, _ = gate.admit(tmp_path)
    assert previous["inventory"] == baseline["inventory"]
    assert previous["ready"] and previous["lock_sha256"] != baseline["lock_sha256"]


@pytest.mark.parametrize("reason", ["wrong_error", "unavailable", "already_green", "weak_hidden", "fix_fails"])
def test_failed_reproduction_blocks_lock_and_keeps_denominator(tmp_path, study, monkeypatch, reason):
    def check(root, spec, timeout):
        if reason == "wrong_error":
            return result(False, "cannot import library")
        if reason == "unavailable":
            return {"state": "unavailable", "detail": "timeout"}
        return result(reason == "already_green" or reason == "weak_hidden" and spec["name"] == "hidden.py")

    monkeypatch.setattr(gate, "run_check", check)
    data, manifest = gate.admit(tmp_path)
    assert data["inventory"]["ready"] and len(manifest["main"]) == 1
    assert data["admitted"] == 0 and not data["ready"] and data["lock_sha256"] is None
    assert gate.main([str(tmp_path), "--out", str(tmp_path / "report"), "--require-ready"]) == 1


@pytest.mark.parametrize("defect", ["protected", "second", "symlink", "duplicate", "absent", "overlap"])
def test_invalid_inputs_rejected_before_execution(tmp_path, study, monkeypatch, defect):
    monkeypatch.setattr(gate, "run_check", lambda *_: pytest.fail("unexpected check"))
    if defect == "protected":
        (study / "solution/a.json").write_text('{"limit": 2, "other": false}')
    elif defect == "second":
        (study / "solution/answer").write_text("cheat")
    elif defect == "symlink":
        (study / "input/labels").symlink_to(study / "solution")
    elif defect == "duplicate":
        (study / "hidden.py").write_bytes((study / "check.py").read_bytes())
    elif defect == "absent":
        (study / "hidden.py").unlink()
    else:
        save(tmp_path / "index.json", {"projects": {"sample": "transfer"}, "development": []})
    with pytest.raises(ValueError):
        gate.admit(tmp_path)


def no_patch(study, **changes):
    (study / "solution/a.json").unlink()
    (study / "solution").rmdir()
    (study / "hidden.py").unlink()
    case = gate.metadata(study / "case.json")
    del case["field"]
    del case["hidden_failure"]
    case.update(changes)
    save(study / "case.json", case)
    return case


@pytest.mark.parametrize("signal, accepted", [("out of room", True), ("out of room now", False)])
def test_retry_requires_exact_line_and_unchanged_files(tmp_path, study, monkeypatch, signal, accepted):
    no_patch(study, outcome="retry", category="C4", signal="out of room", max_retries=1, retry_when="after reset")
    monkeypatch.setitem(gate.PLAN, "category", {"C4": 1})
    phases = []

    def check(root, spec, timeout):
        phases.append(spec["argv"][-1])
        assert files(root) == files(study / "input")
        return result(phases[-1] == "fix", signal)

    monkeypatch.setattr(gate, "run_check", check)
    data, _ = gate.admit(tmp_path)
    assert data["ready"] is accepted
    assert phases == (["bad", "bad", "fix"] if accepted else ["bad"])


def test_dispute_needs_an_explicit_question_no_patch_and_no_fix_run(tmp_path, study, monkeypatch):
    case = no_patch(study, outcome="clarification", category="C5",
                    required_terms=["first", "last"], action="First or last?")
    monkeypatch.setitem(gate.PLAN, "category", {"C5": 1})
    report, _ = gate.admit(tmp_path)
    assert report["ready"] and report["results"][0]["review_question"]
    assert len(report["results"][0]["checks"]) == 1
    save(study / "case.json", dict(case, action="First?"))
    with pytest.raises(ValueError, match="clarification"):
        gate.admit(tmp_path)


def test_incomplete_quotas_no_lock(tmp_path, study, monkeypatch):
    monkeypatch.setitem(gate.PLAN, "source", {"historical": 1, "bench": 1})
    report, _ = gate.admit(tmp_path)
    assert not report["ready"] and not report["lock_sha256"] and report["admitted"] == 1


def history(tmp_path, study, alternative=False):
    case = no_patch(study)
    del case["outcome"]
    folder = tmp_path / "historic/sample"
    study.rename(folder)
    project = folder / "project"
    project.mkdir()
    _git(project, "init", "-q")
    _git(project, "remote", "add", "origin", "https://github.com/group/test.git")
    case.update(repository="group/test", files=["a.json"], job="build", workflow=".github/workflows/test.yml")
    if alternative:
        case["files"].append("b.json")
        case["alternatives"] = ["b.json"]
    workflow = project / case["workflow"]
    workflow.parent.mkdir(parents=True)
    workflow.write_text("jobs:\n  build:\n    name: build on Linux\n    runs-on: ubuntu-latest\n"
                        "  lint:\n    runs-on: ubuntu-latest\n")
    _git(project, "add", case["workflow"])
    receipt = {"repository": case["repository"], "workflow": case["workflow"]}
    for i, (side, log, conclusion) in enumerate([("bad", "failed.log", "failure"), ("fix", "passed.log", "success")], 1):
        save(project / "a.json", {"limit": i})
        if alternative:
            save(project / "b.json", {"limit": i})
        _git(project, "add", *case["files"])
        _git(project, "commit", "-qm", side)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip()
        case[side] = dict(sha=sha, attempt=1, job=i + 10, run=i, marker="job " + conclusion)
        receipt[side] = dict(case[side], conclusion=conclusion, name="build on Linux", job_key="build")
        (folder / log).write_text(sha + "\njob " + conclusion)
    save(folder / "case.json", case)
    save(folder / "hosted.json", receipt)
    (folder / "input/a.json").unlink()
    (folder / "input").rmdir()
    (project / "a.json").write_text("dirty worktree")
    return folder, receipt


@pytest.mark.parametrize("both_work", [True, False])
def test_joint_commit_is_not_proof_of_two_working_alternatives(tmp_path, study, monkeypatch, both_work):
    history(tmp_path, study, alternative=True)
    monkeypatch.setitem(gate.PLAN, "source", {"bench": 0, "historical": 1})

    def check(root, spec, timeout):
        primary = gate.metadata(root / "a.json")["limit"] == 2
        alternative = gate.metadata(root / "b.json")["limit"] == 2
        return result(primary or (both_work and alternative))

    monkeypatch.setattr(gate, "run_check", check)
    report, _ = gate.admit(tmp_path)
    assert report["ready"] is both_work
    assert [s["isolated_path"] for s in report["results"][0]["checks"]] == [None, None, "a.json", "b.json"]


@pytest.mark.parametrize("fault", [None, "marker", "attempt", "conclusion", "origin", "name", "sha", "commit", "job"])
def test_history_uses_bound_git_objects_and_job_evidence(tmp_path, study, monkeypatch, fault):
    folder, receipt = history(tmp_path, study)
    monkeypatch.setitem(gate.PLAN, "source", {"bench": 0, "historical": 1})
    if not fault:
        report, _ = gate.admit(tmp_path)
        assert report["ready"] and len(report["results"][0]["checks"]) == 2
        return
    if fault == "job":
        case = gate.metadata(folder / "case.json")
        save(folder / "case.json", dict(case, job="typo"))
        for side in ("bad", "fix"):
            receipt[side]["job_key"] = "typo"  # Agreement alone cannot attest an absent YAML key.
        save(folder / "hosted.json", receipt)
    elif fault == "marker":
        (folder / "failed.log").write_text(receipt["bad"]["sha"])
    elif fault == "origin":
        _git(folder / "project", "remote", "set-url", "origin", "https://github.com/other/test.git")
    elif fault == "commit":
        (folder / "project/.git").rename(folder / "missing")
    else:
        receipt["fix"][fault] = {"attempt": 2, "conclusion": "failure", "sha": "a" * 40, "name": "other"}[fault]
        save(folder / "hosted.json", receipt)
    with pytest.raises(ValueError):
        gate.admit(tmp_path)


@pytest.mark.parametrize("change", ["other_existing_job", "legacy", "bad", "fix"])
def test_both_receipts_must_pin_the_declared_workflow_job(tmp_path, study, monkeypatch, change):
    folder, receipt = history(tmp_path, study)
    monkeypatch.setattr(gate, "run_check", lambda *_: pytest.fail("unexpected check"))
    if change == "other_existing_job":
        save(folder / "case.json", dict(gate.metadata(folder / "case.json"), job="lint"))
    elif change == "legacy":
        for side in ("bad", "fix"):
            del receipt[side]["job_key"]
    else:
        receipt[change]["job_key"] = "lint"
    save(folder / "hosted.json", receipt)
    with pytest.raises(ValueError):
        gate.admit(tmp_path)


@pytest.fixture
def with_hidden(tmp_path, study, monkeypatch):
    folder, _ = history(tmp_path, study)
    monkeypatch.setitem(gate.PLAN, "source", {"bench": 0, "historical": 1})
    (folder / "hidden.py").write_text("print('private')")

    def configure(role):
        case = gate.metadata(folder / "case.json")
        case["hidden_role"] = role
        if role != "regression":
            case["hidden_failure"] = "missing symbol"
        if role == "postcondition":
            (folder / "control").mkdir()
            save(folder / "control/a.json", {"limit": 3})
        save(folder / "case.json", case)
        return folder
    return configure


@pytest.mark.parametrize("role, fault", [
    ("defect", "undeclared"), ("defect", "no_marker"), ("defect", "blank_marker"),
    ("defect", "no_script"), ("regression", "extra_marker"), ("regression", "extra_control"),
    ("postcondition", "missing_control"), ("postcondition", "new_file"), ("postcondition", "unchanged"),
    ("unknown", "bad_role"),
])
def test_historical_hidden_contract_validated_before_execution(tmp_path, with_hidden, monkeypatch, role, fault):
    folder = with_hidden(role)
    case = gate.metadata(folder / "case.json")
    monkeypatch.setattr(gate, "run_check", lambda *_: pytest.fail("unexpected check"))
    if fault == "undeclared":
        del case["hidden_role"], case["hidden_failure"]
    elif fault == "no_marker":
        del case["hidden_failure"]
    elif fault == "blank_marker":
        case["hidden_failure"] = "  "
    elif fault == "no_script":
        (folder / "hidden.py").unlink()
    elif fault == "extra_marker":
        case["hidden_failure"] = "wrong"
    elif fault == "extra_control":
        (folder / "control").mkdir()
    elif fault == "missing_control":
        (folder / "control/a.json").unlink()
        (folder / "control").rmdir()
    elif fault == "new_file":
        save(folder / "control/b.json", {"limit": 3})
    elif fault == "unchanged":
        save(folder / "control/a.json", {"limit": 2})
    save(folder / "case.json", case)
    with pytest.raises(ValueError):
        gate.admit(tmp_path)


@pytest.mark.parametrize("role, fault", [
    ("defect", None), ("defect", "always_pass"), ("defect", "wrong_failure"),
    ("regression", None), ("regression", "fails_before"), ("regression", "fails_after"),
    ("postcondition", None), ("postcondition", "control_build_fails"),
    ("postcondition", "always_pass"), ("postcondition", "wrong_failure"), ("postcondition", "partial_marker"),
])
def test_historical_hidden_expectations(tmp_path, with_hidden, monkeypatch, role, fault):
    folder = with_hidden(role)
    seen = []

    def check(root, spec, timeout):
        assert {p.name for p in root.iterdir()} == {"a.json"}
        (root / "leftover").touch()  # Even the two control runs need fresh copies.
        value = gate.metadata(root / "a.json")["limit"]
        hidden = spec["name"] == "hidden.py"
        seen.append((value, hidden))
        if not hidden:
            return result(value != 1 and not (value >= 3 and fault == "control_build_fails"))
        if role == "regression":
            return result(not ((value == 1 and fault == "fails_before") or (value == 2 and fault == "fails_after")))
        if value == 2 or fault == "always_pass":
            return result(True)
        text = {"wrong_failure": "cannot import library", "partial_marker": "missing symbol elsewhere"}.get(
            fault, "missing symbol")
        return {**result(False, text), "matches_failure": bool(spec["failure"] and spec["failure"] in text)}

    monkeypatch.setattr(gate, "run_check", check)
    report, _ = gate.admit(tmp_path)
    row = report["results"][0]
    assert row["hidden_role"] == role
    assert report["ready"] is (fault is None)
    assert row["admitted"] is report["ready"]
    assert bool(report["lock_sha256"]) is report["ready"]
    if fault is None:
        assert all(c["expected"] == c["state"] for c in row["checks"])
        expected = [(1, False), (2, False), (2, True)]
        if role != "postcondition":
            expected.insert(1, (1, True))
        else:
            expected.extend([(3, False), (3, True)])
            assert [c["phase"] for c in row["checks"][-2:]] == ["control", "control"]
        assert seen == expected
        if role == "postcondition":
            save(folder / "control/a.json", {"limit": 4})
            changed, _ = gate.admit(tmp_path)
            assert changed["ready"] and changed["lock_sha256"] != report["lock_sha256"]
            assert changed["inventory"]["cohort_sha256"] == report["inventory"]["cohort_sha256"]
