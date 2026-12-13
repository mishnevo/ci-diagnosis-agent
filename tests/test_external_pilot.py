"""Reproduce the two contract types with tiny local files, without upstream projects."""
import json
import subprocess
from pathlib import Path

import pytest

from ci_agent.check_evidence import collect_evidence, collect_failure
from ci_agent.observations import read_json
from ci_agent.open_plan import parse_plan
from ci_agent.open_verify import Contract
from experiments import external_pilot as pilot
from experiments.external_assessment import load_assessments


_PY = ("def main():\n" + "\n" * 649
       + "    print(n_sourced, asml_n_sourced, sap_n_sourced, toyota_n_sourced)\n"
       + "        print(sap_n_sourced)\n" + "    return 0\n")
_MK = ("\n" * 34 + ".PHONY: test-cov lint " + chr(92) + "\n\n        other\n"
       + "lint:\n\tpython -m ruff check src/mars_rec tests examples scripts\n"
       + "\tpython -m ruff format --check src/mars_rec tests examples scripts\n"
       + "test-ci:\n\tpython -m pytest tests --cov=src/mars_rec --cov-branch --cov-report=term --cov-fail-under=70\n")


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    refs = []

    class LocalFiles:
        def __init__(self, path, sha):
            refs.append(sha)
            self.sha = sha

        def file(self, path):
            if path in (pilot._MAKE["workflow"], pilot._PYTHON["workflow"]):
                return b"jobs: {}"
            return {pilot._SCRIPT: _PY, "Makefile": _MK}[path].encode()

    monkeypatch.setattr(pilot, "Revision", LocalFiles)
    evidence = tmp_path / "input.json"
    evidence.write_text("{}")
    out = tmp_path / "bundle"
    args = ["--out", str(out)]
    for kind in ("python", "make"):
        root = tmp_path / kind
        root.mkdir()
        args.extend([f"--{kind}-project", str(root), f"--{kind}-evidence", str(evidence)])
    pilot.main(args)
    assert refs == [case["scope"]["sha"] for case in (pilot._PYTHON, pilot._MAKE)]
    return out, args


def test_descriptors_keep_private_checks_outside_the_public_inputs(bundle):
    out, args = bundle
    expected = load_assessments(out / "assessment.json", ["python-failure", "make-failure"])
    for name, reference in expected.items():
        desc = read_json(out / (name + ".json"))
        contract = Contract(out / desc["contract"])
        replay = read_json(out / desc["replay"])
        assert reference["sha"] == desc["scope"]["sha"] and reference["outcome"] == "recommendation"
        assert contract.response["application"] == [reference["location"]]
        assert len(reference["hidden_checks"]) == len(contract.checks) == 1
        for key in ("contract", "replay"):
            raw = json.dumps(read_json(out / desc[key]))
            assert "fix_sha" not in raw and json.dumps(reference["hidden_checks"][0]["argv"]) not in raw
        ops = {"a": {"op": "passed", "source": "junit_verify", "item": "Build#check"},
               "b": {"op": "mentions", "source": desc["job"], "item": desc["symptom"]}}
        plan = parse_plan(replay["D"][0], operations=ops, locations=[reference["location"]])
        assert set(plan.hypotheses[0].required) == {"a", "b"}
    with pytest.raises(SystemExit):
        pilot.main(args)


@pytest.mark.parametrize("name,before", [("python-failure", _PY), ("make-failure", _MK)], ids=["python", "make"])
def test_contract_reproduces_failure_and_rechecks_the_proposed_edit(bundle, tmp_path, name, before):
    if not Path("/usr/bin/python3").exists() or (name == "make-failure" and not Path("/usr/bin/make").exists()):
        pytest.skip("Development checks require Linux Python and Make")
    out, _ = bundle
    desc = read_json(out / (name + ".json"))
    public = Contract(out / desc["contract"]).checks[0]
    reference = read_json(out / "assessment.json")["cases"][name]
    private = reference["hidden_checks"][0]
    action = read_json(out / desc["replay"])["B"][0]
    work = tmp_path / "check"
    work.mkdir()
    path = work / reference["location"]
    path.parent.mkdir(exist_ok=True)
    path.write_text(before)

    def run(check):
        # Only the small test strings above are passed to these locally generated checks.
        return subprocess.run(check["argv"], cwd=work, text=True, capture_output=True, timeout=20)

    baseline = run(public)
    assert baseline.returncode == 1 and desc["symptom"] in baseline.stdout
    assert collect_failure(work, public["junit"], None, desc["symptom"])["state"] == "passed"
    if name == "make-failure":
        (work / "lint").unlink()
    subprocess.run(["git", "apply", "--no-index", "-"], cwd=work, input=action["patch"], text=True, check=True)
    for check in (public, private):
        (work / "check.xml").unlink()
        result = run(check)
        assert result.returncode == 0 and check["success"] in result.stdout.splitlines()
        assert collect_evidence(work, check)["J"]["state"] == "passed"
