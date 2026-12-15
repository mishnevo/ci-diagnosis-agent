"""The live boundary is exercised against a local HTTP server with a synthetic key."""
import csv
import json
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ci_agent import open_verify
from ci_agent.adviser import Adviser, COMPARISON_OUTPUT_LIMIT, PROMPTS
from ci_agent.investigation import Budget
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
            reply.update(self.server.overrides)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    # Only test traffic is redirected. The configured request must target the pinned HTTPS endpoint.
    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.status = 200
    server.overrides = {}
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
    assert compare.main(["--short-pilot", "--max-usd", "0.10", "--out", str(out), "--provider", "chat-completions",
                         "--modes", "B", "C", "D"]) == 0
    settings = read_json(out / "manifest.json")["settings"]
    assert settings["seed"] == short_pilot.SEED and settings["limits"]["max_model_calls"] == 8
    assert settings["provider_host"] == "api.deepseek.com" and settings["model"] == "deepseek-flash"
    assert settings["max_usd"] == "0.10"
    assert len(calls) == 3
    for call in calls:
        assert call["model"] == settings["model"]
        assert call["thinking"] == {"type": "disabled"} and call["max_tokens"] == 2048
    receipt = read_json(out / "receipt.json")
    assert receipt["max_usd"] == "0.10" and receipt["stop_reason"] is None
    assert receipt["max_model_calls"] == 17
    assert receipt["model_calls"] == 3 and receipt["reported_tokens"] == 360
    assert receipt["estimated_low_usd"] == pytest.approx(3 * (10 * 0.003 + 90 * 0.15 + 20 * 0.6) / 1e6)
    assert receipt["estimated_high_usd"] == 2 * receipt["estimated_low_usd"]
    rendered = short_pilot.receipt_summary(receipt)
    assert "3 из 17" in rendered and "0.000153180 USD" in rendered and "0.10 USD" in rendered
    legacy = {k: v for k, v in receipt.items() if k not in ("max_usd", "stop_reason")}
    assert "Лимит серии не указан" in short_pilot.receipt_summary(legacy)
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
    assert compare.main(["--short-pilot", "--max-usd", "0.10", "--out", str(out), "--provider", "chat-completions",
                         "--modes", "C", "D", "B"]) == 1
    assert len(calls) == 1
    rows = list(csv.DictReader((out / "results.csv").open()))
    assert sorted(r["status"] for r in rows) == ["provider_error", "provider_unavailable", "provider_unavailable"]
    receipt = read_json(out / "receipt.json")
    assert receipt["estimated_high_usd"] is None and receipt["stop_reason"].endswith(f"HTTP {status}")
    assert receipt["model_calls"] == 1
    assert "нет полной оценки" in short_pilot.receipt_summary(receipt)


def test_no_credential_never_calls_provider(tmp_path, endpoint, monkeypatch):
    monkeypatch.delenv("CI_AGENT_API_KEY")
    assert compare.main(["--short-pilot", "--max-usd", "0.10", "--out", str(tmp_path / "blocked"), "--provider", "chat-completions",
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


@pytest.mark.parametrize("value", [None, "", "0", "0.0", "0.01 USD", "0,1", "-0.1", "inf", "NaN", "1e9"])
def test_paid_series_requires_a_positive_decimal_limit(tmp_path, endpoint, value):
    out = tmp_path / "rejected"
    args = ["--short-pilot", "--provider", "chat-completions", "--out", str(out)]
    with pytest.raises(SystemExit):
        compare.main(args + ([] if value is None else ["--max-usd", value]))
    assert not out.exists() and endpoint[1] == []


@pytest.mark.parametrize("modes", ["BCD", "CDB", "DBC"])
def test_preflight_refusal_spends_no_tokens_and_stops_all_modes(tmp_path, endpoint, modes):
    out = tmp_path / "limited"
    assert compare.main(["--short-pilot", "--provider", "chat-completions", "--out", str(out),
                         "--modes", *modes, "--max-usd", "0.000001"]) == 1
    assert not endpoint[1]
    receipt = read_json(out / "receipt.json")
    assert receipt["model_calls"] == 0 and "USD limit" in receipt["stop_reason"]
    rows = list(csv.DictReader((out / "results.csv").open()))
    assert sorted(r["status"] for r in rows) == ["budget_exhausted", "provider_unavailable", "provider_unavailable"]
    blocked = next(r for r in rows if r["status"] == "budget_exhausted")
    assert blocked["model_calls"] == blocked["charged_tokens"] == "0"
    assert blocked["reason"] == receipt["stop_reason"]
    assert all(r["evaluation_status"] == "not_applicable" and not r["passed"] for r in rows)


def test_per_trial_exhaustion_remains_scorable(tmp_path, endpoint, monkeypatch):
    monkeypatch.setitem(short_pilot.LIMITS, "max_model_calls", 0)
    out = tmp_path / "per_trial"
    compare.main(["--short-pilot", "--provider", "chat-completions", "--out", str(out),
                  "--modes", "B", "--max-usd", "0.10"])
    row, = csv.DictReader((out / "results.csv").open())
    assert row["status"] == "budget_exhausted" and row["passed"] == "False"
    assert row["evaluation_status"] == "missing_proposal" and not endpoint[1]


def test_interrupted_response_preserves_incomplete_receipt(tmp_path, endpoint, monkeypatch):
    def interrupt(*args, **kwargs):
        raise IncompleteRead(b"partial")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", interrupt)
    out = tmp_path / "interrupted"
    assert compare.main(["--short-pilot", "--provider", "chat-completions", "--out", str(out),
                         "--modes", "B", "C", "D", "--max-usd", "0.10"]) == 1
    receipt = read_json(out / "receipt.json")
    assert receipt["model_calls"] == 1 and receipt["estimated_high_usd"] is None
    assert receipt["stop_reason"] and receipt["priced_runs"] == 0


def test_reservations_replace_actual_cached_cost_across_fresh_budgets(endpoint):
    # Reserve one full request plus a small amount for a prior cached call.
    spent = Decimal("0.00005106")
    prompt = 64 + len(PROMPTS["oneshot"].encode()) + len(b"{}")
    reserve = Decimal(3 * prompt + 12 * COMPARISON_OUTPUT_LIMIT) / 10_000_000
    pilot = short_pilot.transport(str(reserve + spent))
    _, event = Adviser(pilot).ask("oneshot", {}, Budget())
    assert pilot.spent == spent
    assert event["usage"]["prompt_cache_hit_tokens"] == 10
    # A new adviser still uses the same series allowance.
    _, accepted = Adviser(pilot).ask("oneshot", {}, Budget())
    assert accepted["status"] == "received" and pilot.spent == 2 * spent
    budget = Budget()
    _, refused = Adviser(pilot).ask("oneshot", {}, budget)
    assert refused["status"] == "budget_exhausted" and len(endpoint[1]) == 2
    assert budget.model_calls == budget.charged_tokens == 0
    assert short_pilot.estimate([accepted, refused])[1] == float(spent)


@pytest.mark.parametrize("override", [
    {"model": "unexpected"}, {"model": None}, {"usage": {}},
    {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
    {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "prompt_cache_hit_tokens": 1}},
    {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 13, "prompt_cache_hit_tokens": 1}},
])
def test_unpriced_turn_prevents_follow_up_even_within_one_mode(endpoint, override):
    server, calls = endpoint
    server.overrides = override
    pilot = short_pilot.transport("0.10")
    adviser, budget = Adviser(pilot), Budget()
    _, first = adviser.ask("oneshot", {}, budget)
    _, blocked = adviser.ask("oneshot", {}, budget)
    assert short_pilot.estimate([first]) == (None, None)
    assert pilot.stopped and blocked["status"] == "budget_exhausted"
    assert len(calls) == budget.model_calls == 1


def test_network_failure_does_not_reuse_prior_charge(endpoint, monkeypatch):
    pilot = short_pilot.transport("0.10")
    adviser, budget = Adviser(pilot), Budget()
    adviser.ask("oneshot", {}, budget)
    prior = pilot.spent

    def disconnect(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", disconnect)
    _, error = adviser.ask("oneshot", {}, budget)
    _, blocked = adviser.ask("oneshot", {}, budget)
    assert error["status"] == "provider_error" and blocked["status"] == "budget_exhausted"
    assert budget.model_calls == 2 and pilot.stopped and pilot.spent == prior


def test_workflow_allows_distinct_manually_budgeted_series():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/deepseek.yml").read_text()
    assert "java-refund-clarify) cases=(05 06 07)" in workflow
    assert "transfer-java-refund) cases=(03 05 06)" in workflow
    assert "MAX_USD: ${{ inputs.max_usd }}" in workflow and '--max-usd "$MAX_USD"' in workflow
    assert "  workflow_dispatch:" in workflow and "github.ref == 'refs/heads/main'" in workflow


def test_unpriced_final_turn_sets_nonzero_exit_code(tmp_path, endpoint):
    server, calls = endpoint
    server.overrides = {"model": "unexpected"}
    out = tmp_path / "unpriced"
    assert compare.main(["--short-pilot", "--provider", "chat-completions", "--out", str(out),
                         "--modes", "B", "--max-usd", "0.10"]) == 1
    receipt = read_json(out / "receipt.json")
    assert receipt["stop_reason"] and receipt["estimated_high_usd"] is None
    assert receipt["model_calls"] == len(calls) == 1


@pytest.mark.parametrize("field", ["peak", "off_peak", "documented_version", "source", "cached_input_per_million"])
def test_unknown_rate_stops_before_transmission(endpoint, monkeypatch, field):
    rates = short_pilot.RATES
    monkeypatch.delitem(rates["peak"] if field == "cached_input_per_million" else rates, field)
    with pytest.raises(ValueError):
        short_pilot.transport("0.10")
    assert not endpoint[1]


def test_malformed_action_is_charged_and_excess_cost_blocks_a_retry(endpoint):
    server, calls = endpoint
    server.overrides = {
        "choices": [{"message": {"content": "not JSON"}}],
        "usage": {"prompt_tokens": 40000, "completion_tokens": 100, "total_tokens": 40100,
                  "prompt_cache_miss_tokens": 40000},
    }
    pilot = short_pilot.transport("0.10")
    adviser, budget = Adviser(pilot), Budget(max_tokens=64000)
    _, invalid = adviser.ask("oneshot", {}, budget)
    assert invalid["status"] == "invalid_response" and pilot.spent == Decimal("0.01212")
    assert "reservation" in pilot.stopped
    _, refused = adviser.ask("oneshot", {}, budget)
    assert refused["status"] == "budget_exhausted" and len(calls) == 1


def test_invalid_plans_count_as_unsuccessful_not_an_outage(tmp_path, endpoint):
    server, calls = endpoint
    server.overrides = {"choices": [{"message": {"content": '{"kind":"plan","version":1,"probes":[]}'}}]}
    out = tmp_path / "bad_plans"
    assert compare.main(["--short-pilot", "--max-usd", "0.10", "--out", str(out), "--provider", "chat-completions",
                         "--modes", "D"]) == 0
    row, = csv.DictReader((out / "results.csv").open())
    receipt = read_json(out / "receipt.json")
    assert row["status"] == "invalid_response" and row["passed"] == "False"
    assert row["evaluation_status"] == "missing_proposal"
    assert len(calls) == receipt["model_calls"] == 2
    assert receipt["reported_tokens"] == 240 and not receipt["stop_reason"]


@pytest.mark.parametrize("content,code", [
    ("not-json-probe", "invalid_completion"),
    ('{"location":"nonexistent-probe","cause":"private-probe","patch":"rejected-probe"}',
     "invalid_localization"),
])
def test_one_shot_rejection_is_recorded_without_echoing_content(tmp_path, endpoint, content, code):
    server, calls = endpoint
    server.overrides = {"choices": [{"message": {"content": content}}]}
    out = tmp_path / "rejected"
    assert compare.main(["--short-pilot", "--max-usd", "0.10", "--out", str(out), "--provider", "chat-completions",
                         "--modes", "B"]) == 0
    row, = csv.DictReader((out / "results.csv").open())
    record = read_json(out / row["report"])
    assert row["status"] == "invalid_response" and row["evaluation_status"] == "missing_proposal"
    assert record["investigation"]["rejection_code"] == code
    assert record["proposal"] == {"sha": row["sha"]}
    receipt = read_json(out / "receipt.json")
    assert len(calls) == receipt["model_calls"] == 1
    assert receipt["reported_tokens"] == 120 and not receipt["stop_reason"]
    for path in out.rglob("*"):
        if path.suffix in {".json", ".csv", ".md"} and path.is_file():
            assert not any(token in path.read_text() for token in
                           ("not-json-probe", "nonexistent-probe", "private-probe", "rejected-probe"))
