"""The live boundary is exercised against a local HTTP server with a synthetic key."""
import csv
import json
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ci_agent import open_verify
from ci_agent.observations import read_json
from experiments import compare, short_pilot


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    calls = []
    token = "synthetic-test-credential"
    monkeypatch.setenv("CI_AGENT_API_KEY", token)
    monkeypatch.setenv("CI_AGENT_BASE_URL", "http://localhost:1/bogus")
    monkeypatch.setenv("CI_AGENT_MODEL", "not-the-pilot-model")
    monkeypatch.setattr(compare, "ProcessPoolExecutor", ThreadPoolExecutor)

    def baseline(workspace, check, *args):
        assert "CI_AGENT_API_KEY" not in os.environ
        return {"name": check["name"], "state": "failed", "matches_failure": True,
                "_full_output": "JAR not found"}

    monkeypatch.setattr(open_verify, "run_check", baseline)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            assert self.headers["Authorization"] == "Bearer " + token
            body = self.rfile.read(int(self.headers["Content-Length"]))
            assert token.encode() not in body
            data = json.loads(body)
            calls.append(data)
            if self.server.status != 200:
                self.send_error(self.server.status)
                return
            packet = json.loads(data["messages"][-1]["content"])
            if "context" in packet:
                choice = {"kind": "stop", "version": 1, "reason": "Need more data"}
            elif "incident" in packet:
                choice = {"kind": "stop", "reason": "No more evidence"}
            else:
                choice = {"reason": "Not enough data"}
            reply = {"model": "deepseek-flash", "created": 1797091200,
                     "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                               "prompt_cache_hit_tokens": 10, "prompt_cache_miss_tokens": 90},
                     "choices": [{"message": {"content": json.dumps(choice)}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    # Only test traffic is redirected. The configured request must target the pinned HTTPS endpoint.
    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.status = 200
    original = urllib.request.OpenerDirector.open

    def loopback(self, request, timeout):
        assert request.full_url == "https://api.deepseek.com/chat/completions"
        address = f"http://127.0.0.1:{server.server_port}/chat/completions"
        local = urllib.request.Request(address, data=request.data, headers=request.headers)
        return original(urllib.request.build_opener(urllib.request.ProxyHandler({})), local, timeout=timeout)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", loopback)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server, calls
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        for path in tmp_path.rglob("*"):
            if path.is_file() and path.suffix in {".md", ".json", ".csv"}:
                assert token not in path.read_text()


def test_pilot_freezes_start_and_accounts_for_all_turns(tmp_path, endpoint):
    _, calls = endpoint
    out = tmp_path / "pilot"
    assert compare.main(["--short-pilot", "--out", str(out), "--provider", "chat-completions",
                         "--modes", "B", "C", "D"]) == 0
    settings = read_json(out / "manifest.json")["settings"]
    assert settings["seed"] == short_pilot.SEED and settings["limits"]["max_model_calls"] == 8
    assert settings["provider_host"] == "api.deepseek.com" and settings["model"] == "deepseek-flash"
    assert len(calls) == 3
    for call in calls:
        assert call["model"] == settings["model"]
        assert call["thinking"] == {"type": "disabled"} and call["max_tokens"] == 2048
    receipt = read_json(out / "receipt.json")
    assert receipt["max_model_calls"] == 17
    assert receipt["model_calls"] == 3 and receipt["reported_tokens"] == 360
    assert receipt["estimated_low_usd"] == pytest.approx(3 * (10 * 0.003 + 90 * 0.15 + 20 * 0.6) / 1e6)
    assert receipt["estimated_high_usd"] == 2 * receipt["estimated_low_usd"]
    rows = list(csv.DictReader((out / "results.csv").open()))
    assert [r["mode"] for r in sorted(rows, key=lambda r: int(r["position"]))] == [t["mode"] for t in settings["order"]]
    for row in rows:
        event = read_json(out / row["report"])["investigation"]["events"][0]
        assert event["response_model"] == settings["model"] and event["created_utc"] == 1797091200
        assert not row["cost_usd"]


@pytest.mark.parametrize("status", [401, 402, 403, 429])
def test_http_stop_keeps_the_matrix_without_retry(tmp_path, endpoint, status):
    server, calls = endpoint
    server.status = status
    out = tmp_path / "failed"
    assert compare.main(["--short-pilot", "--out", str(out), "--provider", "chat-completions",
                         "--modes", "C", "D", "B"]) == 1
    assert len(calls) == 1
    rows = list(csv.DictReader((out / "results.csv").open()))
    assert sorted(r["status"] for r in rows) == ["provider_error", "provider_unavailable", "provider_unavailable"]
    assert read_json(out / "receipt.json")["estimated_high_usd"] is None


def test_no_credential_never_calls_provider(tmp_path, endpoint, monkeypatch):
    monkeypatch.delenv("CI_AGENT_API_KEY")
    assert compare.main(["--short-pilot", "--out", str(tmp_path / "blocked"), "--provider", "chat-completions",
                         "--modes", "B"]) == 1
    assert endpoint[1] == []


@pytest.mark.parametrize("args", [["--repeats", "2"], ["--modes", "D-fixed"],
                                  ["--cases", "01", "02", "03", "04"]])
def test_pilot_scope_checked_before_provider(tmp_path, args):
    with pytest.raises(SystemExit):
        compare.main(["--out", str(tmp_path / "invalid"), "--short-pilot", *args])
    assert not (tmp_path / "invalid").exists()


def test_seed_projects_all_combinations_once_per_repeat():
    def schedule(seed):
        return short_pilot.schedule(["01", "05"], "ABCD", 2, seed)
    first = schedule(17)
    assert first == schedule(17) and first != schedule(18)
    assert [r["repeat"] for r in first] == [1] * 8 + [2] * 8
    for i in (0, 8):
        assert {(r["case"], r["mode"]) for r in first[i:i+8]} == {
            (case, mode) for case in ("01", "05") for mode in "ABCD"}


def test_missing_cache_breakdown_or_changed_model_never_priced():
    event = {"usage": {"prompt_tokens": 20, "completion_tokens": 25}}
    assert short_pilot.estimate([event]) == (None, None)
    event["usage"]["prompt_cache_hit_tokens"] = 5
    assert short_pilot.estimate([{**event, "response_model": "unexpected"}]) == (None, None)


def test_incomplete_series_cannot_claim_a_known_total():
    good = dict(mode="B", status="proposed", model_calls=1, reported_tokens=42,
                estimated_low_usd=0.001, estimated_high_usd=0.002)
    missing = dict(mode="C", status="execution_error", model_calls=None)
    result = short_pilot.receipt([good, missing], "chat-completions")
    assert result["model_calls"] is None and result["reported_tokens"] is None
    assert result["estimated_low_usd"] is None and result["estimated_high_usd"] is None
