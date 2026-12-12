import hashlib
import subprocess
import sys

from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from experiments import graph_pilot
from experiments.check_trace import check


def pilot(out, *args):
    return subprocess.run([sys.executable, "-m", "experiments.graph_pilot", "--out", str(out), *args],
                          capture_output=True, text=True, timeout=30)


def test_prepare_only_binds_public_inputs_and_raw_log_bytes(tmp_path):
    root = tmp_path / "prepared"
    result = pilot(root, "--prepare-only")
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in root.iterdir()) == ["01", "02", "03"]
    for folder in root.iterdir():
        assert {p.name for p in folder.iterdir()} == {"project", "logs", "contract.json", "graph.json"}
        graph = read_json(folder / "graph.json")
        revision = Revision(folder / "project")
        item = read_json(folder / "project/contract.json")["artifact"]
        run = graph["scope"]["run"]
        assert type(run) is int and run > 0
        assert set(graph) == {"version", "scope", "sources", "order", "transfers"}
        assert graph["version"] == 1
        assert graph["scope"] == {"repository": "local/transfer", "run": run, "attempt": 1, "sha": revision.sha}
        assert graph["order"] == [["produce", "publish"], ["publish", "receive"], ["receive", "consume"]]
        assert graph["transfers"] == [["produce", "publish", item], ["publish", "receive", item]]
        costs = {"produce": 2, "publish": 1, "receive": 3, "consume": 3}
        assert list(graph["sources"]) == [*costs, "ci.json"]
        for stage, seconds in costs.items():
            path = folder / "logs" / f"{stage}.log"
            assert graph["sources"][stage] == {
                "kind": "log", "name": path.name, "stage": stage, "seconds": seconds,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        assert graph["sources"]["ci.json"] == {
            "kind": "file", "path": "ci.json", "seconds": 0.3,
            "settings": {"build_name": item, "publish_name": item, "consume_name": item},
        }

    folder = root / "01"
    (folder / "contract.json").unlink()  # The external verification contract is irrelevant to diagnosis.
    raw = b"first\r\nsecond\r\n"
    (folder / "logs/produce.log").write_bytes(raw)
    graph = read_json(graph_pilot.write_graph(folder))
    assert graph["sources"]["produce"]["sha256"] == hashlib.sha256(raw).hexdigest()


def test_live_opt_in_forwards_only_diagnosis_inputs_and_handles_missing_report(tmp_path, monkeypatch):
    def failed_cli(cmd, **kwargs):
        assert cmd[:4] == [sys.executable, "-m", "ci_agent", "investigate-open"]
        assert cmd[cmd.index("--provider") + 1] == "chat-completions"
        assert "--contract" not in cmd and "--replay" not in cmd
        assert cmd[cmd.index("--symptom") + 1] == "JAR not found"
        assert [cmd[i + 1] for i, flag in enumerate(cmd) if flag == "--log"] == [
            str(tmp_path / "logs" / f"{stage}.log") for stage in ("produce", "publish", "receive", "consume")]
        return subprocess.CompletedProcess(cmd, 2)

    monkeypatch.setattr(subprocess, "run", failed_cli)
    row = graph_pilot.run(tmp_path, "adaptive", provider="chat-completions", replay=graph_pilot.REPLAY)
    assert row["exit_code"] == 2 and row["status"] == "cli_error" and row["location"] is None


def test_replay_diagnoses_three_incidents_via_both_cli_policies(tmp_path):
    root = tmp_path / "pilot"
    result = pilot(root)
    assert result.returncode == 0, result.stderr + result.stdout
    rows = read_json(root / "summary.json")
    assert [r["location"] for r in rows] == ["produce"] * 2 + ["publish"] * 2 + ["consume"] * 2
    assert [r["policy"] for r in rows] == ["adaptive", "fixed"] * 3
    assert [len(r["probes"]) for r in rows] == [2, 2, 2, 2, 4, 5]
    for row in rows:
        folder = root / row["incident"] / row["policy"]
        report = read_json(folder / "investigation.json")
        assert row["match"] and row["location"] == row["expected"] == report["diagnosis"]["location"]
        assert row["status"] == report["status"] == "diagnosis_only"
        assert row["provider"] == report["provider"] == "replay"
        assert row["probes"] == [step["probe"] for step in report["trace"]]
        first = "publish" if row["policy"] == "adaptive" else "produce"
        assert row["probes"][0].startswith(f"contains:{first}:")
        assert row["usage"] == report["usage"]
        assert row["usage"]["probes"] == len(row["probes"]) == check(report)
        assert row["usage"]["model_calls"] == len(report["events"]) == 1
        assert row["usage"]["verification_runs"] == row["usage"]["api_calls"] == 0
        assert not (folder / "verified.patch").exists()


def test_wrong_localization_fails_pilot_even_when_cli_succeeds(tmp_path):
    root = tmp_path / "pilot"
    replay = read_json(graph_pilot.REPLAY)
    replay[0]["hypotheses"][0]["location"] = "publish"
    path = tmp_path / "wrong.json"
    write_json(path, replay)
    result = pilot(root, "--replay", str(path))
    assert result.returncode == 1, result.stderr + result.stdout
    rows = read_json(root / "summary.json")
    assert all(r["exit_code"] == 0 and r["status"] == "diagnosis_only" for r in rows)
    assert [r["match"] for r in rows] == [False, False, True, True, True, True]
    assert rows[0]["location"] == "publish" and rows[0]["expected"] == "produce"
