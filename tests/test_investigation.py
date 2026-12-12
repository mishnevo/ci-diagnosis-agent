import io
import json
import shutil
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from ci_agent.adviser import Adviser, ChatCompletions
from ci_agent.investigation import Budget, Fact, Probe, hypothesis, investigate
from ci_agent.investigate_cli import conclusions
from ci_agent.observations import read_json, write_json
from ci_agent.python_investigation import run_python_project
from ci_agent.transfer import HYPOTHESES, PROBES, run_local_transfer
from experiments.transfer_cases import CASES, prepare


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("base,deepseek", [
    ("https://api.deepseek.com", True),
    ("https://api.deepseek.com/v1/", True),
    ("https://api.openai.com/v1", False),
])
def test_model_request_uses_provider_output_limit(monkeypatch, base, deepseek):
    def respond(self, request, timeout):
        body = json.loads(request.data)
        assert request.full_url == base.rstrip("/") + "/chat/completions"
        assert body["response_format"] == {"type": "json_object"}
        if deepseek:
            assert body["max_tokens"] == 256 and "max_completion_tokens" not in body
            assert body["thinking"] == {"type": "disabled"}
        else:
            assert body["max_completion_tokens"] == 256 and "max_tokens" not in body
            assert "thinking" not in body
        message = {"role": "assistant", "content": json.dumps({"kind": "stop", "reason": "Incomplete evidence"})}
        return io.BytesIO(json.dumps({"choices": [{"message": message}], "usage": {"total_tokens": 84}}).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", respond)
    transport = ChatCompletions(base, "deepseek-flash" if deepseek else "test-model")
    answer, usage = transport.complete([{"role": "user", "content": "Return JSON."}], 256, 10)
    assert answer["kind"] == "stop" and usage == 84


def test_api_failure_records_status_without_credentials_or_response_body(monkeypatch):
    def fail(self, request, timeout):
        raise urllib.error.HTTPError(request.full_url, 402, "sensitive details", {}, io.BytesIO(b"private"))

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fail)
    adviser = Adviser(ChatCompletions("https://api.deepseek.com", "deepseek-flash", "test-token"))
    reply, event = adviser.ask("open", {}, Budget())
    assert not reply and event["status"] == "provider_error" and event["http_status"] == 402
    assert all(value not in str(event) for value in ("test-token", "private", "sensitive details"))


@pytest.mark.parametrize("policy", ["adaptive", "fixed"])
@pytest.mark.parametrize("slot,location,adaptive,fixed", [
    ("a", "producer", ["published", "produced"], ["produced", "published"]),
    ("b", "publication", ["published", "produced"], ["produced", "published"]),
    ("c", "consumer", ["published", "received", "requested_expected_name", "same_bytes"],
     ["produced", "published", "received", "requested_expected_name", "same_bytes"]),
])
def test_real_handoff_evidence_and_isolated_repair(tmp_path, slot, location, policy, adaptive, fixed):
    project = tmp_path / "project"
    prepare(slot, project)
    field, diagnosis = CASES[slot]
    queries = adaptive if policy == "adaptive" else fixed

    def inputs():
        return {p.relative_to(project): p.read_bytes() for p in project.rglob("*") if p.is_file()}

    before = inputs()
    result = run_local_transfer(project, Budget(), policy)
    initial, candidate = result["rounds"]
    d = initial["investigation"]
    assert initial["stages"]["consume"]["status"] == "missing"
    assert d["policy"] == policy and d["status"] == "confirmed"
    assert (d["diagnosis"]["key"], d["diagnosis"]["location"]) == (diagnosis, location)
    assert [s["probe"] for s in d["trace"]] == queries
    assert result["usage"]["probes"] == len(queries)
    assert d["trace"][0]["separated_pairs"] == 2
    assert d["trace"][0]["score"] == (2 if policy == "adaptive" else 1)
    assert initial["candidate"] == {"file": "ci.json", "key": field, "old": "service-1.0.jar", "new": "service-2.0.jar"}
    assert result["status"] == "verified_repair" and result["usage"]["verification_runs"] == 1
    assert candidate["stages"]["consume"]["status"] == "passed"
    assert candidate["verification"] == {"confirmed": True, "checks": {"P": True, "J": True, "A": True, "K": True}}
    assert inputs() == before


def test_compound_and_verification_budget(tmp_path):
    project = tmp_path / "project"
    prepare("b", project)
    config = read_json(project / "ci.json")
    write_json(project / "ci.json", {**config, "consume_name": "wrong.jar"})
    report = run_local_transfer(project, Budget())
    assert [(r["candidate"]["key"]) for r in report["rounds"] if "candidate" in r] == ["publish_name", "consume_name"]
    assert not report["rounds"][1]["verification"]["confirmed"]
    assert report["rounds"][2]["verification"]["confirmed"]
    assert [r["location"] for r in conclusions(report)] == ["publication", "consumer"]
    stopped = run_local_transfer(project, Budget(max_reruns=1))
    assert stopped["status"] == "verification_budget_exhausted" and stopped["usage"]["verification_runs"] == 1


def test_unknown_does_not_refute_or_count_as_absent():
    answers = {"published": None, "produced": "yes", "received": "no", "requested_expected_name": "yes", "same_bytes": None}
    calls = []
    def read(key):
        calls.append(key)
        return Fact(answers[key], "run-1/" + key)
    result = investigate(context={}, probes=PROBES, initial=HYPOTHESES, read=read, budget=Budget())
    assert result["status"] == "insufficient_evidence" and result["diagnosis"] is None
    assert "not_published" in result["open"] and calls.count("published") == 1
    short = investigate(context={}, probes=PROBES, initial=HYPOTHESES, read=read, budget=Budget(max_probes=1))
    assert short["status"] == "budget_exhausted" and short["trace"][0]["probe"] == "published"
    reserve = investigate(context={}, probes=PROBES, initial=HYPOTHESES, read=read, budget=Budget(seconds=1,reserve_seconds=1),reserve=True)
    assert reserve["status"] == "budget_exhausted" and reserve["trace"] == []


def test_overlapping_predictions_and_stable_cost_tie():
    probes = (Probe("wide", 0.1, ("a","b","c")), Probe("first", 1), Probe("second", 1))
    from ci_agent.investigation import Hypothesis
    a = Hypothesis("a", "C1", "build", {"wide": ("a","b"), "first": ("yes",), "second": ("yes",)}, ("first",))
    b = Hypothesis("b", "C1", "upload", {"wide": ("b","c"), "first": ("no",), "second": ("no",)}, ("first",))
    result = investigate(context={}, probes=probes, initial=[a,b], read=lambda q: Fact("yes","source"), budget=Budget())
    assert result["trace"][0]["probe"] == "first" and result["trace"][0]["alternatives"].get("wide", 0) == 0
    assert result["rejected"] == {"b": ["first"]}


def test_provider_adds_a_falsifiable_new_location_and_deduplicates():
    class Transport:
        def complete(self, messages, max_output, timeout):
            req = json.loads(messages[1]["content"])
            duplicate = {**req["known"][0], "key": "duplicate"}
            return {"hypotheses": [duplicate, {"key":"handoff", "category":"C1", "location":"delivery",
                    "predictions":{"arrived":["no"]}, "required":["arrived"]},
                    {"key":"invalid","category":[],"location":"delivery","predictions":{"invented":["yes"]},"required":["invented"]}]}, 90
    base = hypothesis("consumer", "C1", "consumer", {"arrived": "yes"}, ["arrived"])
    result = investigate(context={"additional_locations":["delivery"]}, probes=[Probe("arrived",1)], initial=[base],
                         read=lambda q:Fact("no","consumer inventory"), budget=Budget(), adviser=Adviser(Transport()))
    assert result["diagnosis"]["key"] == "model/handoff"
    assert result["trace"][0]["added"] == ["model/handoff"]
    assert result["trace"][0]["provider"]["invalid_response"]


def test_http_provider_proposes_reversed_comparison_and_real_tests_verify(tmp_path):
    messages = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages.append((self.path, body))
            assert self.headers["Authorization"] == "Bearer local-test"
            payload = json.loads(body["messages"][1]["content"])
            result = {"operator": ">="} if "expression" in payload else {"hypotheses": []}
            data = json.dumps({"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}],
                               "usage":{"total_tokens":75}}).encode()
            self.send_response(200)
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    project = tmp_path / "demo"
    shutil.copytree(ROOT / "demo", project)
    path = project / "policy.py"
    path.write_text(path.read_text().replace("amount <= limit", "limit > amount"))
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            api = ChatCompletions(f"http://127.0.0.1:{server.server_port}/v1", "test-model", "local-test")
            budget = Budget()
            result = run_python_project(project, tmp_path / "results", budget, "adaptive", Adviser(api))
        finally:
            server.shutdown()
            worker.join()
    assert result["status"] == "verified_repair" and budget.model_calls == 2 and budget.charged_tokens == 150
    decision = result["rounds"][0]["decision"]
    assert decision["proposal_source"] == "model" and decision["action"]["replacement"] == "limit >= amount"
    assert result["rounds"][0]["investigation"]["trace"][-1]["provider"]["operator_decision"] == ">="
    assert result["rounds"][1]["verification"]["confirmed"]
    assert len(messages) == 2 and all(p == "/v1/chat/completions" for p, _ in messages)
    assert "return limit > amount" in path.read_text()


def test_model_budget_and_invalid_edit_do_not_change_project(tmp_path):
    class Transport:
        def complete(self, messages, max_output, timeout):
            return {"hypotheses": [], "operator": "skip tests"}, 60
    adviser = Adviser(Transport())
    budget = Budget(max_tokens=1)
    assert adviser.ask("comparison", {}, budget)[1]["status"] == "budget_exhausted" and budget.model_calls == 0
    project = tmp_path / "demo"
    shutil.copytree(ROOT / "demo", project)
    path = project / "policy.py"
    path.write_text(path.read_text().replace("amount <= limit","amount < limit"))
    result = run_python_project(project, tmp_path / "results", Budget(), "adaptive", adviser)
    assert result["status"] == "diagnosed_only" and result["usage"]["verification_runs"] == 0
    assert "return amount < limit" in path.read_text()


def test_provider_transport_failure_and_bad_usage_are_bounded():
    class Broken:
        def complete(self, *args):
            raise TimeoutError()
    provider = Adviser(Broken())
    budget = Budget(max_model_calls=1)
    assert provider.ask("comparison", {}, budget)[1]["status"] == "provider_error"
    assert budget.charged_tokens > 0 and provider.ask("comparison", {}, budget)[1]["status"] == "budget_exhausted"
