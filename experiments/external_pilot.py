"""Prepare two historical development fixtures from local Git objects and captured evidence.

The prepared replies exercise the comparison protocol. The checks are deliberately
narrower than either hosted workflow. Nothing here runs a project or contacts GitHub.
"""
import argparse
import difflib
from pathlib import Path
from textwrap import indent

from ci_agent.observations import write_json
from ci_agent.open_sources import Revision


_PYTHON = {
    "case": "python-failure", "family": "python-compile",
    "scope": {"repository": "ShirjanKhadka1/investment-analyst-toolkit",
              "sha": "42b38dc7dfb41d36fad4992d78e62e1cc858eee6", "run": 47058769116, "attempt": 1},
    "workflow": ".github/workflows/test.yml", "job": "full", "symptom": "IndentationError: unexpected indent",
}
_MAKE = {
    "case": "make-failure", "family": "make-parse",
    "scope": {"repository": "marlesson/mars-rec",
              "sha": "ab7c51b74cbbff5f2db6d7ce6ec17eee82d24136", "run": 45990942742, "attempt": 1},
    "workflow": ".github/workflows/ci.yml", "job": "lint", "symptom": "missing separator",
}
_SCRIPT = "scripts/evaluate_personas_team.py"

# These are local contract checks, not synthetic claims of a complete hosted test run.
_COMPILE = """
import importlib.util
import py_compile
py_compile.compile(sys.argv[1], cfile="check.pyc", doraise=True)
bytecode = Path("check.pyc").read_bytes()
if len(bytecode) <= 16 or not bytecode.startswith(importlib.util.MAGIC_NUMBER):
    raise ValueError("Missing compiled Python module")
"""
_VERDICT = """
import ast
tree = ast.parse(Path(sys.argv[1]).read_text(encoding="utf-8"))
main, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"]
calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)
         and isinstance(node.func, ast.Name) and node.func.id == "print"]
required = {"n_sourced", "asml_n_sourced", "sap_n_sourced", "toyota_n_sourced"}
if not any(required <= {n.id for n in ast.walk(call) if isinstance(n, ast.Name)} for call in calls):
    raise ValueError("Missing counters in the combined verdict")
"""
_MAKE_DRY_RUN = """
import subprocess
target = sys.argv[1]
Path(target).touch(exist_ok=False)
result = subprocess.run(["/usr/bin/make", "-n", target], capture_output=True, text=True, timeout=15)
if result.returncode:
    raise ValueError(result.stderr[:1200] or "Make dry run failed")
if result.stdout.splitlines() != sys.argv[2:]:
    raise ValueError("The required checks are absent or changed in the Make recipe")
"""


def _check(name, body, *args, failure=None):
    # Keep wrapper, command and expectations outside the files that the model may edit.
    program = """\
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

suite = ET.Element("testsuite")
case = ET.SubElement(suite, "testcase", classname="Build", name="check")
try:
""" + indent(body, "    ") + """
except Exception as error:
    message = str(error)[:1600]
    ET.SubElement(case, "failure").text = message
    print(message)
    raise SystemExit(1)
else:
    print("PASS contract check")
finally:
    ET.ElementTree(suite).write("check.xml", encoding="utf-8")
"""
    check = {"name": name, "argv": ["/usr/bin/python3", "-I", "-c", program, *args],
             "success": "PASS contract check", "junit": {"path": "check.xml", "tests": ["Build#check"]}}
    if failure:
        check["failure"] = failure
    return check


def _patch(revision, path, line):
    """Generate a minimal development reply from the failing revision alone."""
    before = revision.file(path).decode("utf-8").splitlines(True)
    if len(before) <= line:
        raise ValueError("Missing incident lines")
    after = before.copy()
    if path == _SCRIPT:
        if "sap_n_sourced" not in before[line - 1] or "toyota_n_sourced" not in before[line - 2]:
            raise ValueError("Missing Python incident context")
        del after[line - 1]
    else:
        if (not before[line - 1].startswith(".PHONY:") or before[line].strip()
                or " test-cov lint " not in before[line - 1]):
            raise ValueError("Missing Make incident context")
        after[line - 1] = before[line - 1].replace(" test-cov lint ", " test-cov test-ci lint ")
        del after[line]
    return "".join(difflib.unified_diff(before, after, fromfile="a/" + path, tofile="b/" + path))


def _replay(case, revision, path, symbol, line, cause):
    job, symptom = case["job"], case["symptom"]
    log = {"kind": "inspect", "tool": "log", "args": {"name": job + ".log", "find": symptom},
           "hypothesis": "The job failed while parsing a project file.",
           "expect": "A diagnostic identifying the input and line."}
    source = {"kind": "inspect", "tool": "file", "args": {"path": path, "start": line - 5},
              "hypothesis": "An invalid continuation prevents parsing.",
              "expect": "The failing statement and the surrounding lines."}
    answer = {"location": path, "localization": {"stage": job, "file": path, "symbol": symbol},
              "cause": cause, "patch": _patch(revision, path, line)}
    plan = {"kind": "plan", "version": 1, "probes": [
        {"id": "local", "op": "passed", "source": "junit_verify", "item": "Build#check"},
        {"id": "hosted", "op": "mentions", "source": job, "item": symptom}],
        "hypotheses": [{"id": "h1", "location": path, "cause": cause,
                        "predictions": {"local": ["no"], "hosted": ["yes"]}, "required": ["local", "hosted"]}]}
    return {"B": [answer],
            "C": [log, source, {"kind": "propose", **answer,
                                "evidence": [{"id": "E1", "quote": symptom}, {"id": "E2", "line": line}]}],
            "D": [plan, source, {"kind": "propose", **answer, "evidence": {"confirmed_and_file_line": line}}]}


def _fixture(case, project, evidence):
    revision = Revision(project, case["scope"]["sha"])
    revision.file(case["workflow"])
    if case["case"] == "python-failure":
        path, symbol, line = _SCRIPT, "main", 652
        requirement = "Compile the evaluation script while preserving the combined verdict for all four companies."
        cause = "A repeated indented f-string follows the already closed verdict print in main."
        check = _check("verify", _COMPILE, path, failure=case["symptom"])
        extra = _check("verdict", _VERDICT, path)
        fix = "57c1217a03f4e6b0076f530ed0c66341841537a5"
    else:
        path, symbol, line = "Makefile", ".PHONY", 35
        requirement = "Make must resolve both lint and test-ci as phony targets and preserve the original checks."
        cause = "A blank line ends the .PHONY continuation early. Make parses the remaining target names as a new rule."
        check = _check("verify", _MAKE_DRY_RUN, "lint",
                       "python -m ruff check src/mars_rec tests examples scripts",
                       "python -m ruff format --check src/mars_rec tests examples scripts", failure=case["symptom"])
        extra = _check("coverage", _MAKE_DRY_RUN, "test-ci",
                       "python -m pytest tests --cov=src/mars_rec --cov-branch --cov-report=term --cov-fail-under=70")
        fix = "da97114ec4fe046ad8e141592bf8eb173b683142"
    contract = {"target": "verify", "editable": [path], "protected": [case["workflow"]],
                "response": {"application": [path], "requirement": requirement}, "checks": [check]}
    key = case["case"]
    descriptor = {"version": 1, **case, "project": str(project), "evidence": str(evidence),
                  "contract": key + "-contract.json", "replay": key + "-replay.json"}
    private = {"sha": revision.sha, "fix_sha": fix, "location": path, "outcome": "recommendation",
               "localization": {"stage": case["job"], "file": path, "symbol": symbol}, "hidden_checks": [extra]}
    return {key + ".json": descriptor, descriptor["contract"]: contract,
            descriptor["replay"]: _replay(case, revision, path, symbol, line, cause)}, private


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("python", "make"):
        parser.add_argument("--" + kind + "-project", type=Path, required=True)
        parser.add_argument("--" + kind + "-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    files, assessments = {}, {}
    try:
        for case, project, evidence in ((_PYTHON, args.python_project, args.python_evidence),
                                        (_MAKE, args.make_project, args.make_evidence)):
            project, evidence = project.resolve(strict=True), evidence.resolve(strict=True)
            if not evidence.is_file() or not project.is_dir() or out.is_relative_to(project):
                raise ValueError("Use a local repository, a captured evidence file and a separate output directory")
            data, assessments[case["case"]] = _fixture(case, project, evidence)
            files.update(data)
        out.mkdir(parents=True)
        for name, value in files.items():
            write_json(out / name, value)
        write_json(out / "assessment.json", {"version": 1, "cases": assessments})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
