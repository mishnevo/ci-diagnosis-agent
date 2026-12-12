"""Exercise a retry and a newly visible code defect without a live network."""
import difflib
import shutil
from pathlib import Path

from ci_agent.observations import read_json, write_json
from ci_agent.open_verify import Verifier
from .open_transfer import _git

SCENARIOS = ("transient", "persistent", "denied", "compound", "no_signal")
SIGNAL = "HTTP 503 Retry-After: 1"
FAILURE = "Limit service unavailable"
SOURCE = "src/limit_policy.py"
TEST = """\
import json
import sys
import unittest
from pathlib import Path

from runner import run

sys.path.insert(0, "src")
from limit_policy import permits


class LimitTest(unittest.TestCase):
    def test_limit(self):
        reply = json.loads(Path("reply.json").read_text())
        if reply["status"] != 200:
            if "retry_after" in reply:
                print(f'HTTP {reply["status"]} Retry-After: {reply["retry_after"]}', flush=True)
            print("Limit service unavailable", flush=True)
            self.fail("Limit service unavailable")
        limit = reply["limit"]
        for amount, expected in [(99, True), (100, True), (101, False)]:
            if permits(amount, limit) != expected:
                state = "rejected" if expected else "accepted"
                message = f"Amount {amount} {state} at limit {limit}"
                print(message, flush=True)
                self.fail(message)
        print("PASS limit check")


if __name__ == "__main__":
    run(LimitTest)
"""


class ServiceVerifier(Verifier):
    """Only the external fixture response changes between attempts on the same SHA."""

    def __init__(self, revision, contract, baseline, image=None):
        super().__init__(revision, contract, baseline, image)
        self.responses = read_json(revision.root.parent / "service.json")
        self.phase = "initial"

    def retry(self, budget):
        # Keep the recovered dependency available for subsequent public checks.
        self.phase = "repeat"
        return super().retry(budget)

    def _run(self, workspace, check, budget):
        write_json(workspace / "reply.json", self.responses[self.phase])
        return super()._run(workspace, check, budget)


def _inspect(tool, args, hypothesis, expect):
    return {"kind": "inspect", "tool": tool, "args": args, "hypothesis": hypothesis, "expect": expect}


def prepare(folder: Path, scenario: str):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown limit service scenario")
    project = folder / "project"
    (project / "src").mkdir(parents=True)
    (project / "tests").mkdir()
    shutil.copyfile(Path(__file__).with_name("open_cases") / "runner.py", project / "tests/runner.py")
    (project / "tests/check.py").write_text(TEST)
    original = "def permits(amount, limit):\n    return limit >= amount\n"
    (project / SOURCE).write_text(original)
    _git(project, "init", "-q", "--initial-branch=main")
    _git(project, "add", "--", SOURCE, "tests")
    _git(project, "commit", "-qm", "Reference revision")
    good = original.replace("limit >= amount", "amount <= limit")
    current = good.replace("<=", "<") if scenario == "compound" else good
    (project / SOURCE).write_text(current)
    _git(project, "commit", "-qm", "Prepare revision", "--", SOURCE)

    initial = {"status": 503}
    if scenario != "no_signal":
        initial["retry_after"] = 1
    repeat = initial if scenario == "persistent" else {"status": 200, "limit": 100}
    write_json(folder / "service.json", {"initial": initial, "repeat": repeat})
    write_json(folder / "contract.json", {
        "target": "limit", "editable": [SOURCE], "protected": ["tests/*"],
        "response": {"requirement": "Accept amounts up to and including the service limit. Reject larger amounts.",
                     "application": ["src/*"], "retry": {"allowed": scenario != "denied", "signal": SIGNAL}},
        "checks": [{"name": "limit", "argv": ["python3", "-B", "tests/check.py", "limit"],
                    "success": "PASS limit check", "failure": FAILURE,
                    "junit": {"path": "report.xml", "tests": ["LimitTest#test_limit"]}}],
    })

    turns = [
        _inspect("log", {"name": "@original/limit"}, "The dependency may be unavailable.",
                 "Look for a retry indication from the service."),
        {"kind": "retry", "cause": "The limit service did not supply a limit.",
         "evidence": [{"id": "E1", "line": 1}]},
    ]
    if scenario == "compound":
        patch = "".join(difflib.unified_diff(current.splitlines(True), good.splitlines(True),
                                             fromfile="a/" + SOURCE, tofile="b/" + SOURCE))
        turns.extend([
            _inspect("log", {"name": "@retry1/limit"}, "The original error might have cleared.",
                     "Check the outcome once the service is back."),
            _inspect("file", {"path": SOURCE}, "The application may exclude the exact limit.",
                     "Inspect the comparison at the boundary."),
            {"kind": "propose", "cause": "The strict comparison rejects the amount equal to the limit.",
             "evidence": [{"id": "E2", "line": 1}, {"id": "E3", "line": 2}], "patch": patch},
        ])
    write_json(folder / "replay.json", turns)
