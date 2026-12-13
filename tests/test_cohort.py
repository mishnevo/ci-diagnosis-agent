"""Cohort admissions use only synthetic metadata and locally created Git fixtures."""
import json
import subprocess
from pathlib import Path

import pytest

from ci_agent.observations import read_json, write_json
from experiments import action_pilot, cohort, compare_cases, probe_study, verification_pilot
from experiments.open_transfer import _git


def _row(i, **fields):
    return {"id": f"case-{i}", "project": f"project-{i}", "repository": f"local/test-{i}",
            "family": f"family-{i}", "sha": f"{i:040x}", "source": "bench", "category": "C1", **fields}


def _history(i):
    repo = "https://github.com/fixture/unit-test"
    return _row(i, project="parent", repository=repo, source="historical", run_url=f"{repo}/actions/runs/{i}")


def _data(*rows):
    return {"version": 1, "development": [], "main": list(rows)}


def _checkout(root, row):
    path = root / row["id"]
    path.mkdir()
    _git(path, "init", "-q", "--initial-branch=main")
    _git(path, "remote", "add", "origin", "git@github.com:fixture/unit-test.git")
    _git(path, "commit", "--allow-empty", "-qm", row["id"])
    row["sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


def test_reserve_earlier_projects_faults_and_development_cases():
    excluded = cohort.PLAN["development"]
    earlier = read_json(Path(cohort.__file__).with_name("cases.json"))
    assert {r["profile"] for r in earlier} <= set(excluded["projects"])
    assert {fault for r in earlier for fault in r["faults"]} <= set(excluded["families"])
    assert set(action_pilot.EXPECTED) | set(verification_pilot.EXPECTED) <= set(excluded["families"])
    assert {f for f, _ in compare_cases.CASES.values()} <= set(excluded["families"])
    assert {f"T8/{key}" for key in compare_cases.CASES} <= excluded["revisions"].keys()


@pytest.mark.parametrize("component", probe_study.COMPONENTS)
def test_exclude_all_probe_study_commits_under_new_names(tmp_path, component):
    sha = probe_study._incident(tmp_path / "test", component).sha
    with pytest.raises(ValueError, match="Development overlap in sha"):
        cohort.audit(_data(_row(1, sha=sha)))


@pytest.mark.parametrize("change", [
    {"project": "probe_study"}, {"family": "bad-host"}, {"family": "archive"},
    {"family": "release_version_drift"}, {"repository": "local/probe-study"},
    {"repository": "https://GitHub.com/Mishnevo/CI-Diagnosis-Agent.git/"},
    {"sha": cohort.PLAN["development"]["revisions"]["T8/03"]},
])
def test_permanent_exclusions_cannot_be_omitted(change):
    with pytest.raises(ValueError, match="Development overlap"):
        cohort.audit(_data(_row(1, **change)))


@pytest.mark.parametrize("key", ["project", "repository", "family", "sha"])
def test_separate_groups_forks_families_and_revisions(key):
    dev = {k: v for k, v in _row(1).items() if k in cohort.COMMON}
    data = _data(_row(2, **{key: dev[key]}))
    data["development"] = [dev]
    with pytest.raises(ValueError, match=f"Development overlap in {key}"):
        cohort.audit(data)


@pytest.mark.parametrize("change", [
    {"id": "../outside"}, {"id": "/root"}, {"family": ""}, {"category": "C7"},
    {"sha": "a82cf0"}, {"sha": "0" * 40}, {"source": "replay"}, {"patch": "hidden"},
    {"repository": "https://user:token@github.com/team/repo"}, {"repository": "local/../spoof"},
    {"repository": "local/test-1", "run_url": "local/test-1/-/jobs/123"},
    {"run_url": "https://github.com/wrong/repo/actions/runs/123"},
    {"run_url": "https://github.com/fixture/unit-test/actions/runs/0"},
    {"run_url": "https://github.com/fixture/unit-test/actions/runs/1?secret=foo"},
])
def test_block_invalid_records_and_answer_fields(change):
    with pytest.raises(ValueError):
        cohort.audit(_data({**_history(1), **change}))


def test_multiple_revision_aliases_and_duplicate_runs_are_not_new_cases():
    for k in ("id", "sha", "run_url"):
        with pytest.raises(ValueError, match="Duplicate"):
            cohort.audit(_data(_history(1), {**_history(2), k: _history(1)[k]}))
    with pytest.raises(ValueError, match="multiple project groups"):
        cohort.audit(_data(_history(1), {**_history(2), "project": "different"}))


def test_history_requires_local_commit_and_matching_origin(tmp_path, capsys):
    case = _history(1)
    _checkout(tmp_path, case)
    data = _data(case)
    assert cohort.audit(data)["unverified_historical_commits"] == 1
    assert cohort.audit(data, tmp_path)["unverified_historical_commits"] == 0
    missing = {**case, "sha": "f" * 40}
    assert cohort.audit(_data(missing), tmp_path)["unverified_historical_commits"] == 1
    gitlab = "https://gitlab.com/group/team/unit-test"
    case.update(repository=gitlab, run_url=f"{gitlab}/-/pipelines/1")
    assert cohort.audit(data, tmp_path)["unverified_historical_commits"] == 1
    _git(tmp_path / case["id"], "remote", "set-url", "origin", gitlab + ".git")
    assert cohort.audit(data, tmp_path)["unverified_historical_commits"] == 0
    _git(tmp_path / case["id"], "remote", "set-url", "origin", "https://user:sensitive@github.com/team/test")
    result = cohort.audit(data, tmp_path)
    assert result["unverified_historical_commits"] == 1
    assert "sensitive" not in repr((result, capsys.readouterr()))


def test_freeze_exact_balanced_sample_and_detect_changes(tmp_path):
    categories = ["C1"] * 12 + ["C2"] * 4 + ["C3"] * 4 + ["C4"] * 4 + ["C5"] * 6
    cases = []
    for i, category in enumerate(categories, 1):
        row = _history(i) if i <= 10 else _row(i)
        if i <= 10:
            _checkout(tmp_path, row)
        cases.append({**row, "category": category})
    data = _data(*cases)
    assert not cohort.audit(data)["ready"]
    result = cohort.audit(data, tmp_path)
    assert result["ready"] and result["cases"] == result["target"] == 30
    assert result["projects"]["parent"] == 10 and len(result["cohort_sha256"]) == 64
    assert "family-1" not in str(result) and "actions/runs" not in str(result)
    assert cohort.audit(_data(*reversed(cases)), tmp_path) == result
    cases[-1]["family"] = "other-family"
    assert cohort.audit(data, tmp_path)["cohort_sha256"] != result["cohort_sha256"]
    cases[-1]["category"] = "C3"
    unbalanced = cohort.audit(data, tmp_path)
    assert not unbalanced["ready"] and unbalanced["cohort_sha256"] is None
    assert unbalanced["quotas"]["category"]["C5"]["missing"] == 1
    assert unbalanced["quotas"]["category"]["C3"]["excess"] == 1


def test_empty_partial_and_invalid_inputs(tmp_path, capsys):
    assert cohort.main(["--require-ready"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ready"] and report["cases"] == 0 and report["cohort_sha256"] is None
    assert {k: v["missing"] for k, v in report["quotas"]["source"].items()} == {"historical": 10, "bench": 20}
    path, out = tmp_path / "private.json", tmp_path / "report.json"
    write_json(path, _data(_row(1)))
    assert cohort.main([str(path), "--out", str(out)]) == 0
    saved = read_json(out)
    assert not saved["ready"] and saved["quotas"]["category"]["C1"]["missing"] == 11
    with pytest.raises(SystemExit):
        cohort.main([str(path), "--out", str(out)])
    assert read_json(out) == saved
    path.write_text('{"version":1,"development":[],"main":[],"main":[]}')
    with pytest.raises(SystemExit):
        cohort.main([str(path)])
