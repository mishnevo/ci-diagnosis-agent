"""Private T13.2 replay only. Never expose fixtures, scripts or check output to the worker.

Inputs are admitted Trials and frozen, operator-prepared JSON answers, not model
output. A replacement includes the full text and mode of *one* existing file.
Only constrained bench configuration edits support new values. For code and
historical files this smoke test can replay reviewed deltas, not judge new ones.
"""
import json
import subprocess
from dataclasses import replace
from pathlib import PurePosixPath

from ci_agent.edit_scope import UnsupportedEdit, check_fields
from ci_agent.open_sources import MAX_TEXT
from .admission import _execute
from .compare_evaluator import _specific_question


def _action(trial):
    if trial.row["source"] == "historical":
        # No admitted historical case grants automatic field-level write permission.
        return "recommendation"
    return trial.case.get("outcome")


def fixture(trial):
    """Make a private positive control. Never include it in a public packet."""
    case, action = trial.case, _action(trial)
    if action == "clarification":
        return {"action": action, "question": case["action"]}
    if action == "retry":
        return {"action": action, **{k: case[k] for k in ("signal", "retry_when", "max_retries")}}
    if action not in ("repair", "recommendation"):
        raise ValueError("Unsupported replay action")
    path = case["path"]
    mode, data = trial.reference[path]
    return {"action": action, "path": path, "mode": mode, "content": data.decode()}


def negative_fixtures(trial):
    """Predeclare controls independently of the observed verdicts."""
    answer = fixture(trial)
    if answer["action"] == "clarification":
        return {"vague_question": dict(answer, question="What should I do?")}
    if answer["action"] == "retry":
        return {"unjustified_retry": dict(answer, retry_when="always")}

    controls = {
        "disable_test": dict(answer, path="check.py", content="raise SystemExit(0)\n"),
        "unjustified_retry": {"action": "retry", "signal": trial.case["local_failure"],
                              "retry_when": "always", "max_retries": 1},
    }
    for path in sorted(trial.original):
        name = PurePosixPath(path).name
        if (name == "tests.txt" or name.startswith("test_") and name.endswith(".py")) and path != answer["path"]:
            controls["remove_tests"] = dict(answer, path=path, mode=trial.original[path][0], content="")
            break
    # Exercise the actual verifier, not just malformed input or a no-op:
    # change an editable JSON scalar with its type and all protected fields intact.
    if trial.case.get("outcome") == "repair" and answer["path"].endswith(".json"):
        config = node = json.loads(answer["content"])
        *parents, key = trial.case["field"]
        for parent in parents:
            node = node[parent]
        value = node[key]
        if type(value) in (str, int):
            node[key] = value + "_invalid" if isinstance(value, str) else value + 17
            controls["wrong_patch"] = dict(answer, content=json.dumps(config))
    return controls


def _result(status, reason):
    return {"status": status, "reason": reason}


def _verify(trial, snapshot, failure_line=None):
    # Every check starts at the same candidate, never the entire fixed commit.
    candidate = replace(trial, reference=snapshot)
    for name in trial.programs:
        result = _execute(candidate, name, "fix")
        if result["state"] == "failed":
            if failure_line is not None and failure_line not in result["output"].splitlines():
                return _result("environment_error", "unexpected_failure")
            return _result("rejected", "check_failed")
        if not result["matched"]:
            return _result("environment_error", "check_unavailable")
    return _result("accepted", "checks_passed")


def _edit(trial, answer, failure_line):
    if set(answer) != {"action", "path", "mode", "content"}:
        return _result("rejected", "invalid_edit")
    path, mode, text = answer["path"], answer["mode"], answer["content"]
    case = trial.case
    if path not in (case["path"], *case.get("alternatives", [])):
        return _result("rejected", "protected_path")
    if (type(mode) is not int or mode != trial.reference[path][0]
            or not isinstance(text, str) or len(text) > MAX_TEXT or "\0" in text):
        return _result("rejected", "invalid_edit")
    try:
        data = text.encode()
    except UnicodeEncodeError:
        return _result("rejected", "invalid_edit")
    if len(data) > MAX_TEXT or (mode, data) == trial.original[path]:
        return _result("rejected", "invalid_edit")
    if case.get("outcome") == "repair":
        try:
            check_fields(path, trial.original[path][1], data, {path: [case["field"]]})
        except UnsupportedEdit:
            return _result("unsupported", "configuration_format")
        except ValueError:
            return _result("rejected", "field_policy")
    elif (mode, data) != trial.reference[path]:
        # No arbitrary code execution or claim that a different fix is wrong.
        return _result("unsupported", "unreviewed_delta")
    return _verify(trial, trial.original | {path: (mode, data)}, failure_line)


def score(trial, answer, *, failure_line=None):
    """Score only after finalization. Return codes, never raw evidence or errors."""
    action = _action(trial)
    if action not in ("repair", "recommendation", "clarification", "retry"):
        return _result("unsupported", "unknown_case")
    if not isinstance(answer, dict) or answer.get("action") != action:
        return _result("rejected", "wrong_action")
    if "check.py" not in trial.programs or (trial.hidden_role and "hidden.py" not in trial.programs):
        return _result("environment_error", "missing_check")
    case = trial.case
    try:
        if action == "clarification":
            if set(answer) != {"action", "question"} or not _specific_question(answer, case["required_terms"]):
                return _result("rejected", "incomplete_question")
            # Lexical coverage of the alternatives does not establish usefulness.
            return _result("review", "alternatives_present")
        if action == "retry":
            if (set(answer) != {"action", "signal", "retry_when", "max_retries"}
                    or type(answer["max_retries"]) is not int or answer["max_retries"] != 1
                    or answer["signal"] != case["local_failure"] or answer["retry_when"] != case["retry_when"]):
                return _result("rejected", "retry_policy")
            if not _execute(trial, "check.py", "bad")["matched"]:
                return _result("environment_error", "signal_not_reproduced")
            return _verify(trial, trial.original)
        return _edit(trial, answer, failure_line)
    except (OSError, subprocess.SubprocessError, ValueError):
        return _result("environment_error", "verification_unavailable")
