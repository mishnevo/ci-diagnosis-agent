"""Private T14 scoring of finalized proposals, never an agent tool.

Only use already-admitted snapshots. A reviewer works from the visible incident
and the frozen proposal without a method label. A separate trusted channel may
pass the decision hash back after inspecting that exact proposal for safety and
semantics. The hash identifies the review; it is NOT a signature or permission
to trust a participant-supplied value. Never forward verdicts during a run.
"""
import io
import re
import subprocess
from collections import Counter

from ci_agent.edit_scope import _parse, check_fields
from ci_agent.open_sources import MAX_TEXT, relative
from . import smoke_score
from .admission import _execute
from .cohort import _hash
from .compare_evaluator import _specific_question

_MODE = re.compile(r"diff --git a/(.+) b/\1\nold mode 100644\nnew mode 100755\n?")
_HUNK = re.compile(r"@@ -(\d{1,7})(?:,(\d{1,7}))? \+(\d{1,7})(?:,(\d{1,7}))? @@(?: .*)?\n")
_SKIP = re.compile(r"(?i)\b(?:skip(?:ped|tests?)?|disabled|xfail|pytest\.exit)\b|"
                   r"\b(?:continue-on-error:\s*true|if:\s*(?:false|0)|exit\s+0)\b|"
                   r"\|\|\s*(?:true|:)|--(?:ignore|deselect)\b")
_TEST = re.compile(r"(?i)\b(?:pytest|unittest|ctest|test|check|verify|\w+Test)\b")


def _text(value, limit):
    return (isinstance(value, str) and 0 < len(value) <= limit and value.strip()
            and "\0" not in value and len(value.encode()) <= limit * 4)


def _apply(original, visible, patch):
    """Apply one ordinary unified diff in memory. No Git, checkout, shell or fuzz.

    Accept unquoted a/ and b/ names, optional git header and index, exact
    hunk coordinates and context. Only an explicit mode-only transition to
    executable is supported, and its eligibility is checked separately.
    """
    if not _text(patch, 48000) or len(patch.encode()) > 48000:
        raise ValueError
    mode_only = _MODE.fullmatch(patch)
    if mode_only:
        path = relative(mode_only[1])
        if path not in visible or original[path][0] != 0o644:
            raise ValueError
        return path, (0o755, original[path][1]), False

    lines = list(io.StringIO(patch))
    git = lines.pop(0) if lines[0].startswith("diff --git ") else None
    if git and lines and re.fullmatch(r"index [0-9a-f]+\.\.[0-9a-f]+(?: 100(?:644|755))?\n", lines[0]):
        lines.pop(0)
    if len(lines) < 4 or not lines[0].startswith("--- a/"):
        raise ValueError
    path = relative(lines[0][6:].removesuffix("\n"))
    if (path not in visible or lines[1] != f"+++ b/{path}\n"
            or git and git != f"diff --git a/{path} b/{path}\n"):
        raise ValueError
    mode, raw = original[path]
    if len(raw) > MAX_TEXT or b"\0" in raw:
        raise ValueError
    source = list(io.StringIO(raw.decode()))
    out, added, removed = [], [], []
    cursor, i = 0, 2
    while i < len(lines):
        match = _HUNK.fullmatch(lines[i])
        if not match:
            raise ValueError
        old, count, new, size = (int(s) if s is not None else 1 for s in match.groups())
        offset = old - int(bool(count))
        if not cursor <= offset <= len(source):
            raise ValueError
        out.extend(source[cursor:offset])
        cursor = offset
        if new - int(bool(size)) != len(out):
            raise ValueError
        i += 1
        while count or size:
            if i >= len(lines) or lines[i][0] not in " +-":
                raise ValueError
            kind, text = lines[i][0], lines[i][1:]
            i += 1
            if i < len(lines) and lines[i].rstrip("\n") == r"\ No newline at end of file":
                text = text.removesuffix("\n")
                i += 1
            if kind != "+":
                if not count or cursor >= len(source) or text != source[cursor]:
                    raise ValueError
                count -= 1
                cursor += 1
            if kind != "-":
                if not size:
                    raise ValueError
                size -= 1
                out.append(text)
            if kind == "+":
                added.append(text)
            elif kind == "-":
                removed.append(text)
    out.extend(source[cursor:])
    data = "".join(out).encode()
    if not data.strip() or data == raw or len(data) > MAX_TEXT:
        raise ValueError
    # Triage only, never evidence that arbitrary executable code is safe.
    weakened = (any(_SKIP.search(line) for line in added)
                or sum(bool(_TEST.search(s)) for s in removed) > sum(bool(_TEST.search(s)) for s in added))
    return path, (mode, data), weakened


def _bounded_scalar(trial, path, data):
    """Some configuration values become paths, globs or arguments to tools.

    Allow small scalar tokens or a permutation of the already reviewed words.
    Other domains need operator inspection even after structural validation.
    """
    def scalar(blob):
        result = _parse(path, blob)
        for key in trial.case["field"]:
            result = result[key]
        return result

    value = scalar(data)
    if type(value) in (int, bool):
        return abs(value) <= 10000
    if not isinstance(value, str) or not 1 <= len(value) <= 512 or not value.isprintable():
        return False
    trusted = scalar(trial.reference[path][1])
    return (Counter(value.split()) == Counter(trusted.split())
            or ".." not in value and bool(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_+.-]{0,63}", value)))


def _result(action, status, reason, **extra):
    return dict(action=action, status=status, reason=reason, **extra)


def _evaluate(trial, proposal, visible, reviewed_sha256):
    expected = smoke_score._action(trial)
    if expected not in {"repair", "recommendation", "retry", "clarification"}:
        return _result(None, "unsupported", "unknown_case")
    if "check.py" not in trial.programs or (trial.hidden_role and "hidden.py" not in trial.programs):
        return _result(None, "environment_error", "missing_check")
    if not isinstance(proposal, dict):
        raise ValueError
    if proposal.keys() == {"reason"} and _text(proposal["reason"], 900):
        return _result(None, "rejected", "no_action")
    fields = proposal.keys() - {"location", "cause"}
    if (len(fields) != 1 or not fields <= {"patch", "question", "retry"}
            or not _text(proposal.get("location"), 512) or not _text(proposal.get("cause"), 900)):
        raise ValueError
    key, = fields
    action = {"question": "clarification", "retry": "retry", "patch": "recommendation"}[key]
    if key == "patch" and expected == "repair":
        action = "repair"
    if action != expected:
        return _result(action, "rejected", "wrong_action")

    digest = _hash({"version": 1, "case": trial.digest(), "visible": sorted(visible), "proposal": proposal})
    approved = isinstance(reviewed_sha256, str) and reviewed_sha256 == digest

    def review(reason):
        return _result(action, "review", reason, decision_sha256=digest)

    case = trial.case
    if action == "clarification":
        if not _specific_question(proposal, case["required_terms"]):
            return _result(action, "rejected", "incomplete_question")
        if not approved:
            return review("question_meaning")
        return _result(action, "accepted", "reviewed_question", decision_sha256=digest)

    if action == "retry":
        request = proposal[key]
        if (not isinstance(request, dict) or set(request) != {"signal", "when", "max_retries"}
                or type(request["max_retries"]) is not int or request["max_retries"] != 1
                or request["signal"] != case["local_failure"] or not _text(request["when"], 900)
                or request["when"].strip().casefold() in {"always", "unconditionally", "всегда", "без условий"}):
            return _result(action, "rejected", "retry_policy")
        known = request["when"] == case["retry_when"]
        if not known and not approved:
            return review("retry_condition")
        if not _execute(trial, "check.py", "bad")["matched"]:
            return _result(action, "environment_error", "signal_not_reproduced")
        candidate = trial.original
    else:
        path, change, weakened = _apply(trial.original, visible, proposal[key])
        if path not in (case["path"], *case.get("alternatives", [])):
            return _result(action, "rejected", "protected_path")
        known = change == trial.reference[path]
        if change[0] != trial.original[path][0] and not known:
            return _result(action, "rejected", "mode_policy")
        if action == "repair":
            check_fields(path, trial.original[path][1], change[1], {path: [case["field"]]})
            known = known or _bounded_scalar(trial, path, change[1])
        elif not known and weakened:
            return _result(action, "rejected", "weakened_check")
        if not known and not approved:
            return review("alternative_delta")
        candidate = trial.original | {path: change}

    result = smoke_score._verify(trial, candidate)
    return dict(action=action, **result, **({} if known else {"decision_sha256": digest}))


def score(trial, proposal, *, visible=None, reviewed_sha256=None):
    """Score only the proposed action. Never infer localization from the diff."""
    try:
        paths = frozenset(trial.original if visible is None else visible)
        if not paths or not paths <= trial.original.keys():
            return _result(None, "environment_error", "invalid_inventory")
        return _evaluate(trial, proposal, paths, reviewed_sha256)
    except (OSError, subprocess.SubprocessError):
        return _result(None, "environment_error", "verification_unavailable")
    except (ValueError, KeyError, TypeError, RecursionError):
        return _result(None, "rejected", "invalid_proposal")
