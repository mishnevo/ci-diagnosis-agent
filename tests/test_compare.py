"""Exercise the comparison entry point without depending on Docker, JDK or a paid provider."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from ci_agent import open_verify
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from examples.transfer.pipeline import stage
from experiments import compare, compare_cases, compare_evaluator


@pytest.fixture
def runner(monkeypatch):
    def run(workspace, check, *args):
        for op in ("produce", "publish", "receive", "consume"):
            result = stage(op, workspace, workspace / "build")
        passed = result["status"] == "passed"
        if passed:
            jar = workspace / "build/received" / result["requested"]
            (workspace / "release.jar").write_bytes(jar.read_bytes())
        return {"name": check["name"], "state": "passed" if passed else "failed",
                "matches_failure": not passed, "_full_output": check["success" if passed else "failure"]}

    monkeypatch.setattr(open_verify, "run_check", run)
    monkeypatch.setattr(compare, "ProcessPoolExecutor", ThreadPoolExecutor)


def test_matrix_freezes_inputs_before_independent_assessment(tmp_path, runner, monkeypatch):
    out = tmp_path / "comparison"
    evaluate = compare_evaluator.evaluate
    seen = []

    def external(folder, expected, proposal, **kwargs):
        reports = list((out / "runs").glob("*/*/*.json"))
        assert len(reports) == 16
        assert not list(folder.rglob("replay.json"))
        assert not Revision(folder / "project").git("status", "--porcelain")
        seen.append(proposal["sha"])
        return evaluate(folder, expected, proposal, **kwargs)

    monkeypatch.setattr(compare_evaluator, "evaluate", external)
    assert compare.main(["--out", str(out), "--cases", "03", "--repeats", "2", "--samples", "1"]) == 0
    manifest = read_json(out / "manifest.json")
    summary = read_json(out / "summary.json")
    assert summary["cases"] == 1 and summary["runs"] == 16
    assert summary["pairs"]["C/D"]["paired_runs"] == 2
    for group in summary["modes"].values():
        assert group["localization"] == {key: {"match": 2} for key in ("stage", "file", "symbol")}
    assert manifest["settings_sha256"] == compare.digest(manifest["settings"])
    with (out / "results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(seen) == 16 and len(set(seen)) == 1
    assert {r["start_sha256"] for r in rows} == {manifest["cases"][0]["start_sha256"]}
    assert len({r["plans_sha256"] for r in rows if r["mode"] in ("D", "D-fixed")}) == 1
    for row in rows:
        record = read_json(out / row["report"])
        if row["mode"].startswith("D"):
            assert compare.check_trace.check(record) == record["investigation"]["replayed_probes"]
        assert record["run"]["mode"] == row["mode"]
        assert row["passed"] == "True" and record["evaluation"]["checks"]["consume"] == "passed"
        assert row["localization_symbol"] == row["localization_file"] == row["localization_stage"] == "match"
        assert record["proposal"]["localization"] == {"file": "ci.json", "stage": "consume",
                                                      "symbol": "consume_name"}
        assert not row["reported_tokens"] and not row["cost_usd"]
        assert record["run"]["verification_runs"] == int(row["mode"] not in ("A", "B", "D-no-precheck"))
        assert record["proposal"]["sha"] == row["sha"] == seen[0]
    with pytest.raises(SystemExit):
        compare.main(["--out", str(out)])


def test_partial_calibration_cannot_silently_change_the_experiment(tmp_path, runner, monkeypatch):
    prepare = compare_cases.prepare

    def incomplete(folder, case, **kwargs):
        if case == "03":
            raise ValueError("Missing second copy")
        return prepare(folder, case, **kwargs)

    monkeypatch.setattr(compare_cases, "prepare", incomplete)
    out = tmp_path / "partial"
    assert compare.main(["--out", str(out), "--cases", "01", "03", "--modes", "B", "D"]) == 1
    summary = read_json(out / "summary.json")
    assert summary["runs"] == 4
    assert summary["modes"]["B"]["statuses"] == {"proposed": 1, "input_unavailable": 1}
    assert summary["modes"]["D"]["statuses"] == {"calibration_unavailable": 1, "input_unavailable": 1}


def test_missing_provider_keeps_rules_and_empty_model_scores(tmp_path, runner, monkeypatch):
    monkeypatch.delenv("CI_AGENT_MODEL", raising=False)
    out = tmp_path / "unavailable"
    assert compare.main(["--out", str(out), "--cases", "03", "--modes", "A", "B",
                         "--provider", "chat-completions"]) == 1
    result = read_json(out / "summary.json")["modes"]
    assert result["A"]["metrics"]["passed"]["rate"] == 1
    assert result["B"]["statuses"] == {"provider_unavailable": 1}
    assert result["B"]["metrics"]["passed"]["rate"] is None


def test_comparison_transport_receives_public_packet_only(tmp_path, runner, monkeypatch):
    out = tmp_path / "service"
    monkeypatch.setenv("CI_AGENT_MODEL", "test-model")
    monkeypatch.setenv("CI_AGENT_API_KEY", "synthetic-secret")
    calls = []

    def spy(self, messages, *args):
        payload = json.loads(messages[-1]["content"])
        calls.append(payload.get("incident", payload.get("context", {})).get("comparison", payload))
        return {"kind": "stop", "version": 1, "reason": "Missing details"}, 42

    monkeypatch.setattr(compare.ChatCompletions, "complete", spy)
    monkeypatch.setattr(compare_cases, "scripts", lambda *args: pytest.fail("Live mode loaded Replay"))
    assert compare.main(["--out", str(out), "--cases", "03", "--modes", "B", "C", "D",
                         "--provider", "chat-completions"]) == 0
    packet = read_json(out / "inputs/03/start.json")
    assert calls == [packet] * 3 and set(packet) == set(compare.compare_baselines.START_FIELDS)
    assert not any("synthetic-secret" in path.read_text() for path in out.rglob("*.json"))


@pytest.mark.parametrize("key", ["04", "05", "06", "07"])
def test_failed_preparation_does_not_leave_private_turns(tmp_path, monkeypatch, key):
    def fail(*args):
        raise ValueError("unavailable")

    monkeypatch.setattr(compare_cases._Capture, "run", fail)
    for replay in (False, True):
        folder = tmp_path / str(replay)
        with pytest.raises(ValueError, match="unavailable"):
            compare_cases.prepare(folder, key, replay=replay)
        assert not list(folder.rglob("replay.json"))


def test_modified_bundle_is_not_sent_for_grading(tmp_path, runner):
    out = tmp_path / "fresh"
    assert compare.main(["--out", str(out), "--cases", "03", "--modes", "A"]) == 0
    row = read_json(out / "runs/03/A/001.json")["run"]
    write_json(out / "inputs/03/start.json", {"sha": "another"})
    row = compare._score((out, row, read_json(out / "manifest.json")["cases"][0]))
    assert row["evaluation_status"] == "evaluation_unavailable" and row["passed"] is None
