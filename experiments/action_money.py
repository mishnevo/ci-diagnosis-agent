"""C5 recommendation fixture and post-investigation checks outside the agent's inputs."""
import tempfile
from pathlib import Path

from ci_agent.investigation import Budget
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from ci_agent.open_verify import Contract, Verifier
from . import open_pilot


REQUIREMENT = "Округлять сумму возврата до ближайшего цента. Ровно половину цента округлять вверх."
DISPUTED = "Регламент требует округлять половину цента к чётному числу. Требования теста и регламента расходятся."
QUESTION = ("Регламент требует округлять половину цента до чётного числа центов, а тест ожидает округления вверх. "
            "Какой результат считать верным для 10.005 — 10.00 или 10.01?")


def prepare(folder, ambiguous=False, *, record=True):
    open_pilot.prepare(folder, "money", record=record)
    contract = read_json(folder / "contract.json")
    rule = {"requirement": DISPUTED, "disputed": True} if ambiguous else {"requirement": REQUIREMENT}
    contract["response"] = {"application": ["src/*"], **rule}
    write_json(folder / "contract.json", contract)
    if ambiguous and record:
        turns = read_json(folder / "replay.json")
        turns[-1] = {"kind": "clarify", "question": QUESTION, "evidence": turns[-1]["evidence"],
                     "cause": "The implementation rounds ties to even. The test expects 10.01 for 10.005."}
        write_json(folder / "replay.json", turns)


def _hidden_check(name, samples):
    # Reuse the read-only runner. The additional inputs and answers are supplied
    # only to the separate evaluator, never to the checkout or agent contract.
    program = f"""\
import sys
sys.path.insert(0, 'tests')
from check import ContractTest
from runner import run

class ExtraSettlement(ContractTest):
    def test_{name}(self):
        self.settle({samples!r})
        print('PASS {name}')

run(ExtraSettlement)
"""
    return {"name": name, "argv": ["python3", "-I", "-B", "-c", program, name],
            "success": "PASS " + name,
            "junit": {"path": "report.xml", "tests": ["ExtraSettlement#test_" + name]}}


def evaluate(folder, image=None):
    """Assess one completed recommendation, never promoting it to an automatic fix."""
    report_path = folder / "result/investigation.json"
    if not report_path.is_file():
        return {"passed": False, "reason": "No investigation report"}
    report = read_json(report_path)
    patch = (report.get("recommendation") or {}).get("patch")
    spec = read_json(folder / "contract.json")
    response = spec.pop("response", {})
    if report.get("status") != "recommendation" or not patch or response.get("requirement") != REQUIREMENT:
        return {"passed": False, "reason": "No recommendation on a settled requirement"}
    revision = Revision(folder / "project")
    if report.get("context", {}).get("sha") != revision.sha:
        return {"passed": False, "reason": "The report belongs to a different revision"}

    spec["checks"].extend([
        _hidden_check("extra_ties", [("12.345", "12.35"), ("1.995", "2.00"), ("7.025", "7.03")]),
        _hidden_check("extra_normal", [("3.1249", "3.12"), ("3.1251", "3.13"), ("0", "0.00")]),
    ])
    with tempfile.TemporaryDirectory(prefix="ci-money-evaluation-") as tmp:
        root = Path(tmp)
        write_json(root / "checks.json", spec)
        verifier = Verifier(revision, Contract(root / "checks.json"), root / "snapshot", image)
        try:
            outcome = verifier.run(patch, Budget())
        except ValueError as exc:
            return {"passed": False, "reason": str(exc)}
    return {"passed": outcome["passed"], "sha": revision.sha, "conditions": outcome["conditions"],
            "checks": {row["name"]: row["state"] for row in outcome["checks"]}}
