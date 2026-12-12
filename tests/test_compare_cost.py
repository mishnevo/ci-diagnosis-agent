"""Token accounting against synthetic API envelopes only."""
import io
import json
import urllib.request

import pytest

from ci_agent.adviser import Adviser, ChatCompletions
from ci_agent.investigation import Budget
from ci_agent.open_investigation import Replay
from experiments.compare_cost import accounting, validate_tariff


RATES = {"version": "fixture/1", "model": "fixture", "input_per_million": 2, "output_per_million": 4}
CACHED = {**RATES, "cached_input_per_million": 0.5}
USAGE = {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}
UNKNOWN = {"prompt_tokens": None, "completion_tokens": None, "reported_tokens": None, "cost_usd": None}


def mock_provider(monkeypatch, *envelopes):
    responses = iter(envelopes)
    requests = []

    def respond(self, request, timeout):
        requests.append(json.loads(request.data))
        usage, answer = next(responses)
        if isinstance(answer, Exception):
            raise answer
        message = {"content": answer}
        return io.BytesIO(json.dumps({"choices": [{"message": message}], "usage": usage}).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", respond)
    return Adviser(ChatCompletions("https://api.deepseek.com", "fixture", "private-key")), requests


def test_comparison_phases_and_measured_cost(monkeypatch):
    usage = {**USAGE, "prompt_cache_hit_tokens": 50, "prompt_cache_miss_tokens": 30, "private": "do not log"}
    other = {**USAGE, "prompt_tokens_details": {"cached_tokens": 10, "raw": "do not log"}}
    provider, requests = mock_provider(monkeypatch, (usage, '{"cause":"sensitive"}'), (other, '{}'))
    budget = Budget(max_tokens=32000)
    _, single = provider.ask("oneshot", {}, budget)
    _, iterative = provider.ask("open", {"incident": {"comparison": {}}}, budget)
    assert requests[0]["max_tokens"] == requests[1]["max_tokens"] == 2048
    for key in ("location", "patch", "question", "reason"):
        assert key in requests[0]["messages"][0]["content"]
    assert "location" in requests[1]["messages"][0]["content"]
    assert "do not log" not in repr([single, iterative])
    assert "private-key" not in repr(single) and "sensitive" not in repr(single)
    assert single["usage"]["prompt_cache_miss_tokens"] == 30
    assert iterative["usage"]["prompt_cache_hit_tokens"] == 10
    assert accounting([single, iterative], "fixture", CACHED) == {
        "prompt_tokens": 160, "completion_tokens": 40, "reported_tokens": 200,
        "cost_usd": (100 * 2 + 60 * 0.5 + 40 * 4) / 1e6,
    }


def test_missing_usage_after_real_call_and_invalid_json(monkeypatch):
    provider, _ = mock_provider(monkeypatch, (USAGE, 'bad'), (None, '{}'), (None, TimeoutError()))
    budget = Budget(max_tokens=30000, max_model_calls=3)
    _, invalid = provider.ask("oneshot", {}, budget)
    assert invalid["status"] == "invalid_response" and invalid["usage"] == USAGE
    assert invalid["charged_tokens"] == 100
    assert accounting([invalid], "fixture", RATES)["cost_usd"] == 0.00024
    _, missing = provider.ask("oneshot", {}, budget)
    _, failed = provider.ask("oneshot", {}, budget)
    assert failed["status"] == "provider_error"
    assert all("usage" not in e and e["charged_tokens"] > 0 for e in (missing, failed))
    assert accounting([invalid, failed], "fixture", RATES) == UNKNOWN
    assert budget.charged_tokens == sum(e["charged_tokens"] for e in (invalid, missing, failed))


@pytest.mark.parametrize("bad", [{"patch": "private-key"}, {"args": ["\ud800"]},
                                  {"args": {"Authorization: Bearer token": "hello"}}])
def test_unsafe_provider_strings_never_reach_the_report(monkeypatch, bad):
    provider, _ = mock_provider(monkeypatch, (USAGE, json.dumps(bad)))
    reply, event = provider.ask("oneshot", {}, Budget(max_tokens=30000))
    assert not reply and "private-key" not in repr(event)
    assert event["status"] == "invalid_response" and event["reported_tokens"] == 100


def test_reservations_and_measurements_are_separate(monkeypatch):
    provider, _ = mock_provider(monkeypatch, ({"total_tokens": 110}, '{}'), (USAGE, '{}'))
    budget = Budget(max_tokens=30000, max_model_calls=2)
    _, total = provider.ask("oneshot", {}, budget)
    _, full = provider.ask("oneshot", {}, budget)
    _, stopped = provider.ask("oneshot", {}, budget)
    assert stopped["status"] == "budget_exhausted"
    assert accounting([total, full], "fixture", RATES) == {**UNKNOWN, "reported_tokens": 210}
    assert accounting([full, stopped], "fixture", RATES)["cost_usd"] == 0.00024
    assert accounting([full], "other", RATES)["cost_usd"] is None
    assert accounting([full], "fixture")["cost_usd"] is None
    _, replay = Adviser(Replay([{}])).ask("oneshot", {}, Budget())
    assert replay["charged_tokens"] > 0
    assert accounting([replay], "fixture", RATES) == UNKNOWN
    assert accounting([], "fixture", RATES) == UNKNOWN


def test_over_budget_response_still_records_counts(monkeypatch):
    usage = {"prompt_tokens": 8000, "completion_tokens": 2000, "total_tokens": 10000}
    provider, _ = mock_provider(monkeypatch, (usage, '{}'))
    reply, event = provider.ask("oneshot", {}, Budget(max_tokens=5000))
    assert not reply and event["status"] == "budget_exceeded"
    assert event["usage"] == usage and event["charged_tokens"] == event["reported_tokens"] == 10000
    assert accounting([event], "fixture", RATES)["cost_usd"] == 0.024


@pytest.mark.parametrize("detail", [
    {}, {"prompt_cache_hit_tokens": 81}, {"prompt_cache_miss_tokens": 82},
    {"prompt_cache_hit_tokens": 20, "prompt_cache_miss_tokens": 30},
    {"total_tokens": 99, "prompt_cache_hit_tokens": 10},
])
def test_unpriced_or_inconsistent_usage_gives_no_cache_price(detail):
    assert accounting([{"usage": {**USAGE, **detail}}], "fixture", CACHED)["cost_usd"] is None


@pytest.mark.parametrize("detail", [
    {"prompt_cache_miss_tokens": 40}, {"prompt_cache_hit_tokens": 40},
    {"prompt_cache_miss_tokens": 40, "prompt_cache_hit_tokens": 40},
])
def test_one_complete_side_of_cache_split_is_sufficient(detail):
    assert accounting([{"usage": {**USAGE, **detail}}], "fixture", CACHED)["cost_usd"] == 0.00018


@pytest.mark.parametrize("bad", [
    None, {}, {**RATES, "model": ""}, {**RATES, "version": True}, {**RATES, "output_per_million": float("inf")},
    {**RATES, "input_per_million": -1}, {**RATES, "input_per_million": False}, {**RATES, "extra": 0},
    {**RATES, "cached_input_per_million": float("nan")},
])
def test_tariff_rejects_unversioned_negative_or_ambiguous_prices(bad):
    assert validate_tariff(RATES) == RATES
    with pytest.raises(ValueError):
        validate_tariff(bad)
