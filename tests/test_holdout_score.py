"""Private T14 evaluator with synthetic, deliberately untrusted proposals only."""
import difflib
import json

import pytest

from experiments import admission
from experiments.holdout_score import score


def proposal(path="config.json", old='{"n":1,"tests":true}', new='{"n":2,"tests":true}'):
    patch = "".join(difflib.unified_diff([old + "\n"], [new + "\n"], "a/" + path, "b/" + path))
    return dict(location=path, cause="bad value", patch=patch)


@pytest.fixture
def config(monkeypatch):
    trial = admission.Trial(
        {"source": "bench"}, dict(path="config.json", field=["n"], outcome="repair",
                                  local_failure="too low", hidden_failure="odd value"),
        {"config.json": (0o644, b'{"n":1,"tests":true}\n'), "tests.txt": (0o644, b"run\n")},
        {"config.json": (0o644, b'{"n":2,"tests":true}\n'), "tests.txt": (0o644, b"run\n")},
        {"check.py": "check", "hidden.py": "hidden"}, {})
    checks = []

    def verify(root, spec, timeout):
        assert {p.name for p in root.iterdir()} == {"config.json", "tests.txt"}
        checks.append(spec["name"])
        value = json.loads((root / "config.json").read_bytes())["n"]
        (root / "leftover").touch()
        ok = value % 2 == 0 if spec["name"] == "hidden.py" else value > 1
        return {"state": "passed" if ok else "failed", "output": "private text"}

    monkeypatch.setattr(admission, "run_check", verify)
    return trial, checks


def test_new_scalar_not_compared_to_reference_and_false_location_not_inferred(config):
    trial, checks = config
    alt = dict(proposal(new='{"n":4,"tests":true}'), location="tests.txt")
    assert score(trial, alt)["status"] == "accepted"
    other = proposal(new='{"n":3,"tests":true}')
    verdict = score(trial, other)
    assert verdict["status"] == "rejected" and verdict["reason"] == "check_failed"
    assert "private" not in repr(verdict)
    assert checks == ["check.py", "hidden.py"] * 2
    assert b'"n":1' in trial.original["config.json"][1]


@pytest.mark.parametrize("patch", [
    "not a diff", proposal()["patch"] * 2,
    proposal()["patch"].replace("a/config.json", "a/.git/HEAD"),
    proposal()["patch"].replace("config.json", "../config.json"),
    proposal()["patch"].replace("b/config", "b/not_config"),
    proposal()["patch"].replace("@@ -1 +1", "@@ -2 +1"),
    proposal()["patch"].replace("@@ -1 +1", "@@ -1 +2"),
    proposal()["patch"].replace("@@ -1 +1", "@@ -1,2 +1"),
    proposal()["patch"].replace('":1', '":7'), proposal()["patch"] + "\0",
    "diff --git a/x b/x\n" + proposal()["patch"],
    "diff --git a/config.json b/config.json\nold mode 100644\nnew mode 100755\n",
    proposal(new='{"n":2,"tests":false}')["patch"], proposal(new='{"n":1,"tests":true}')["patch"],
    proposal(new='{"n":2,"tests":true,"n":3}')["patch"], proposal(new="")["patch"],
    proposal("tests.txt", "run", "disabled")["patch"], "a" * 48001, "\udfff",
])
def test_bad_delta_fails_closed_even_with_a_hash(config, patch):
    trial, checks = config
    assert score(trial, dict(proposal(), patch=patch), reviewed_sha256="a" * 64)["status"] == "rejected"
    assert not checks


def test_visible_inputs_and_envelope_are_strict(config):
    trial, checks = config
    assert score(trial, proposal(), visible=["tests.txt"])["status"] == "rejected"
    assert score(trial, proposal(), visible=["unknown"])["status"] == "environment_error"
    for item in (None, {}, dict(proposal(), question="?"), dict(proposal(), reviewed_sha256="x"),
                 dict(proposal(), cause=[]), {"reason": "not enough evidence"}):
        assert score(trial, item)["status"] == "rejected"
    assert not checks


def test_unknown_paths_or_globs_in_configuration_not_autoexecuted(config):
    trial, checks = config
    trial.original["config.json"] = (0o644, b'{"n":"a"}\n')
    trial.reference["config.json"] = (0o644, b'{"n":"b"}\n')
    for value in ("/dev/random", "../parent", "**/*/*", "x\u0000y", "x" * 1024):
        item = proposal(old='{"n":"a"}', new=json.dumps({"n": value}))
        assert score(trial, item)["status"] == "review"
    assert not checks


def test_missing_or_unavailable_checks_are_distinct_from_wrong_answers(config, monkeypatch):
    trial, checks = config
    monkeypatch.setattr(admission, "run_check", lambda *_: {"state": "unavailable"})
    assert score(trial, proposal())["status"] == "environment_error"
    del trial.programs["hidden.py"]
    assert score(trial, proposal())["status"] == "environment_error"
    trial.case["outcome"] = "unknown"
    assert score(trial, proposal())["status"] == "unsupported"


def test_blind_approval_bound_to_case_allowed_paths_and_exact_answer(monkeypatch):
    trial = admission.Trial(
        {"source": "historical"}, dict(path="main.py", alternatives=["tool"], local_failure="broken"),
        {"main.py": (0o644, b"old\n"), "tool": (0o644, b"runner\n")},
        {"main.py": (0o644, b"gold\n"), "tool": (0o755, b"runner\n")},
        {"check.py": "trusted"}, {})
    seen = []

    def verify(root, *_):
        seen.append(((root / "main.py").read_text(), (root / "tool").stat().st_mode & 0o777))
        return {"state": "passed" if "bug" not in seen[-1][0] else "failed"}

    monkeypatch.setattr(admission, "run_check", verify)
    item = proposal("main.py", "old", "alternative")
    result = score(trial, item)
    assert result["status"] == "review" and "gold" not in repr(result)
    pin = result["decision_sha256"]
    assert score(trial, dict(item, cause="another case"), reviewed_sha256=pin)["status"] == "review"
    assert score(trial, item, visible=["main.py"], reviewed_sha256=pin)["status"] == "review"
    trial.programs["check.py"] = "new program"
    assert score(trial, item, reviewed_sha256=pin)["status"] == "review"
    trial.programs["check.py"] = "trusted"
    assert not seen
    assert score(trial, item, reviewed_sha256=pin)["status"] == "accepted"
    bad = proposal("main.py", "old", "bug")
    bad_pin = score(trial, bad)["decision_sha256"]
    assert score(trial, bad, reviewed_sha256=bad_pin)["status"] == "rejected"
    known = proposal("main.py", "old", "gold")
    known["patch"] = "diff --git a/main.py b/main.py\nindex 12cd..aa34 100644\n" + known["patch"]
    assert score(trial, known)["status"] == "accepted"
    alt = dict(item, patch="diff --git a/tool b/tool\nold mode 100644\nnew mode 100755\n")
    assert score(trial, alt)["status"] == "accepted"
    assert seen == [("alternative\n", 0o644), ("bug\n", 0o644), ("gold\n", 0o644), ("old\n", 0o755)]


@pytest.mark.parametrize("replacement", ["exit 0", "python -m pytest || true", "continue-on-error: true",
                                         "pytest.mark.skip", "run: echo done"])
def test_obvious_check_suppression_never_enters_review(config, replacement):
    trial, checks = config
    trial.row["source"] = "historical"
    del trial.case["outcome"]
    trial.original["config.json"] = (0o644, b"python -m pytest\n")
    item = proposal(old="python -m pytest", new=replacement)
    assert score(trial, item)["reason"] == "weakened_check"
    assert not checks


def test_retry_condition_requires_semantic_review_and_one_reproduced_signal(monkeypatch):
    trial = admission.Trial(
        {"source": "bench"}, dict(outcome="retry", local_failure="busy", retry_when="after release"),
        {"f": (0o644, b"old")}, {}, {"check.py": "trusted"}, {})
    phases = []

    def verify(root, spec, _):
        assert (root / "f").read_bytes() == b"old"
        phases.append(spec["argv"][-1])
        if phases[-1] == "bad":
            return {"state": "failed", "matches_failure": True, "output": signal}
        return {"state": "passed"}

    monkeypatch.setattr(admission, "run_check", verify)
    request = dict(signal="busy", when="once the lock has been released", max_retries=1)
    item = dict(location="f", cause="busy", retry=request)
    for change in (dict(signal="other"), dict(max_retries=True), dict(max_retries=2), dict(when="always")):
        assert score(trial, dict(item, retry=request | change))["status"] == "rejected"
    result = score(trial, item)
    assert result["status"] == "review" and not phases
    signal = "not busy"
    assert score(trial, item, reviewed_sha256=result["decision_sha256"])["status"] == "environment_error"
    assert phases == ["bad"]
    signal = "busy"
    assert score(trial, item, reviewed_sha256=result["decision_sha256"])["status"] == "accepted"
    assert phases == ["bad", "bad", "fix"]


def test_question_language_not_automatically_accepted():
    trial = admission.Trial(
        {"source": "bench"}, dict(outcome="clarification", required_terms=["left", "right"]),
        {"f": (0o644, b"old")}, {}, {"check.py": "trusted"}, {})
    item = dict(location="f", cause="ambiguous", question="Choose left or right?")
    result = score(trial, item)
    assert result["status"] == "review"
    assert score(trial, item, reviewed_sha256=result["decision_sha256"])["status"] == "accepted"
    for new in ("Choose left?", "Choose left or right.", "left or rightward?"):
        assert score(trial, dict(item, question=new))["status"] == "rejected"
