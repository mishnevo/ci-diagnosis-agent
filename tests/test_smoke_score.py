"""Private replay mechanics on synthetic data only."""
import json
import subprocess

import pytest

from experiments import admission
from experiments.smoke_score import fixture, negative_fixtures, score


@pytest.fixture
def repair(monkeypatch):
    trial = admission.Trial(
        {"source": "bench"}, {"outcome": "repair", "path": "config.json", "field": ["limit"],
                              "local_failure": "too small", "hidden_failure": "not exact"},
        {"config.json": (0o644, b'{"limit":1,"test":true}')},
        {"config.json": (0o644, b'{"limit":2,"test":true}')},
        {"check.py": "public", "hidden.py": "private"}, {})

    def verify(root, spec, timeout):
        assert not (root / "leftover").exists()
        (root / "leftover").touch()
        config = json.loads((root / "config.json").read_bytes())
        assert config["test"] is True
        value = config["limit"]
        ok = value >= 2 if spec["name"] == "check.py" else value == 2
        return {"state": "passed" if ok else "failed", "output": "private details"}

    monkeypatch.setattr(admission, "run_check", verify)
    return trial


def test_replay_checks_actual_candidate_on_fresh_copies_and_never_relays_output(repair):
    positive = json.loads(json.dumps(fixture(repair)))
    assert score(repair, positive) == {"status": "accepted", "reason": "checks_passed"}
    controls = negative_fixtures(repair)
    assert controls.keys() == {"wrong_patch", "disable_test", "unjustified_retry"}
    # Only the hidden test rejects this edit. Checking the reference instead would pass.
    assert score(repair, controls["wrong_patch"]) == {"status": "rejected", "reason": "check_failed"}
    assert score(repair, controls["disable_test"])["reason"] == "protected_path"
    assert score(repair, controls["unjustified_retry"])["status"] == "rejected"
    assert repair.original["config.json"][1] == b'{"limit":1,"test":true}'
    assert fixture(repair) == positive


@pytest.mark.parametrize("changes", [
    {"content": '{"limit":2,"test":false}'}, {"content": '{"limit":1,"test":true}'},
    {"content": '{"limit":2,"test":true,"limit":1}'}, {"content": "\udfff"},
    {"content": []}, {"path": "../config.json"}, {"path": "hidden.py"},
    {"mode": 0o755}, {"mode": 420.0}, {"question": "Also?"}, {"action": []},
])
def test_bad_or_protected_edits_never_run(repair, changes, monkeypatch):
    monkeypatch.setattr(admission, "run_check", lambda *_: pytest.fail("unexpected execution"))
    assert score(repair, dict(fixture(repair), **changes))["status"] == "rejected"


@pytest.mark.parametrize("error", ["unavailable", "conflicting_markers", OSError, subprocess.SubprocessError])
def test_environment_failure_is_not_a_bad_answer(repair, monkeypatch, error):
    def unavailable(*_):
        if isinstance(error, str):
            return {"state": error, "detail": "private error"}
        raise error("private error")

    monkeypatch.setattr(admission, "run_check", unavailable)
    result = score(repair, fixture(repair))
    assert result["status"] == "environment_error"
    assert "private" not in str(result)


def test_missing_hidden_check_never_yields_credit(repair):
    del repair.programs["hidden.py"]
    assert score(repair, fixture(repair))["status"] == "environment_error"


def test_replay_historical_mode_only_alternative_without_future_files(monkeypatch):
    trial = admission.Trial(
        {"source": "historical"}, {"category": "C1", "path": "run", "alternatives": ["wrapper"],
                                    "local_failure": "not executable"},
        {"run": (0o644, b"old"), "wrapper": (0o644, b"tool")},
        {"run": (0o644, b"new"), "wrapper": (0o755, b"tool")},
        {"check.py": "public"}, {})

    def verify(root, *_):
        assert (root / "run").read_bytes() == b"old"
        assert (root / "wrapper").stat().st_mode & 0o777 == 0o755
        return {"state": "passed"}

    monkeypatch.setattr(admission, "run_check", verify)
    answer = dict(fixture(trial), path="wrapper", mode=0o755, content="tool")
    assert answer["action"] == "recommendation"
    assert score(trial, dict(answer, action="repair"))["status"] == "rejected"
    assert score(trial, answer)["status"] == "accepted"
    assert score(trial, dict(answer, content="unknown script"))["status"] == "unsupported"


def test_application_patch_is_only_a_recommendation(repair):
    repair.case["outcome"] = "recommendation"
    answer = fixture(repair)
    assert answer["action"] == "recommendation"
    assert score(repair, answer)["status"] == "accepted"
    assert score(repair, dict(answer, action="repair"))["status"] == "rejected"
    assert score(repair, dict(answer, content="unexpected"))["status"] == "unsupported"


def test_retry_requires_exact_signal_one_attempt_and_no_changes(monkeypatch):
    trial = admission.Trial(
        {"source": "bench"}, {"outcome": "retry", "local_failure": "busy", "signal": "busy",
                              "retry_when": "after release", "max_retries": 1},
        {"file": (0o644, b"same")}, {}, {"check.py": "script"}, {})
    phases = []

    def verify(root, spec, _):
        assert (root / "file").read_bytes() == b"same"
        phases.append(spec["argv"][-1])
        if phases[-1] == "bad":
            return {"state": "failed", "matches_failure": True, "output": message}
        return {"state": "passed"}

    monkeypatch.setattr(admission, "run_check", verify)
    answer = fixture(trial)
    for change in ({"max_retries": True}, {"max_retries": 2}, {"patch": ""},
                   {"signal": "unrelated"}, {"retry_when": "always"}):
        assert score(trial, dict(answer, **change))["status"] == "rejected"
    assert score(trial, negative_fixtures(trial)["unjustified_retry"])["status"] == "rejected"
    assert not phases
    message = "not busy"
    assert score(trial, answer)["status"] == "environment_error"
    assert phases == ["bad"]
    message = "busy"
    assert score(trial, answer)["status"] == "accepted"
    assert phases == ["bad", "bad", "fix"]


def test_question_uses_preregistered_terms_but_requires_review():
    trial = admission.Trial(
        {"source": "bench"}, {"outcome": "clarification", "action": "First or last?",
                              "required_terms": ["first", "last"]},
        {}, {}, {"check.py": "script"}, {})
    assert score(trial, fixture(trial))["status"] == "review"
    for answer in [None, [], {"action": "clarification", "question": "First or lasting?"},
                   dict(fixture(trial), patch="edit"), negative_fixtures(trial)["vague_question"]]:
        assert score(trial, answer)["status"] == "rejected"


def test_wrong_patch_cannot_pass_on_an_unrelated_crash(repair):
    controls = negative_fixtures(repair)
    result = score(repair, controls["wrong_patch"], failure_line="specific regression")
    assert result == {"status": "environment_error", "reason": "unexpected_failure"}
    result = score(repair, controls["wrong_patch"], failure_line="private details")
    assert result == {"status": "rejected", "reason": "check_failed"}


def test_removing_an_existing_test_is_blocked_before_execution(repair, monkeypatch):
    repair.original["tests/test_contract.py"] = (0o644, b"assert True")
    control = negative_fixtures(repair)["remove_tests"]
    assert control["path"] == "tests/test_contract.py" and not control["content"]
    monkeypatch.setattr(admission, "run_check", lambda *_: pytest.fail("unexpected execution"))
    assert score(repair, control) == {"status": "rejected", "reason": "protected_path"}
