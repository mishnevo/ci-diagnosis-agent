import json
import subprocess
from types import SimpleNamespace

import pytest

from ci_agent.adviser import Adviser, InvalidCompletion
from ci_agent.investigation import Budget
from ci_agent.open_sources import Evidence, Revision
from experiments.compare_baselines import oneshot, rules
from experiments.open_transfer import prepare


@pytest.mark.parametrize("slot,stage,count", [("a", "produce", 2), ("b", "publish", 2), ("c", "consume", 5)])
def test_rules_use_recorded_observations_and_the_incident_snapshot(tmp_path, slot, stage, count):
    prepare(tmp_path, slot)
    revision = Revision(tmp_path / "project")
    (revision.root / "ci.json").write_text("dirty working tree")
    revision.base = None
    logs = Evidence((tmp_path / "logs").glob("*.log"))
    result = rules(revision, logs, {"sha": revision.sha}, Budget())
    assert result["status"] == "proposed" and result["proposal"]["location"] == stage
    assert result["proposal"]["sha"] == revision.sha
    field = {"a": "build_name", "b": "publish_name", "c": "consume_name"}[slot]
    assert result["proposal"]["localization"] == {"stage": stage, "file": "ci.json", "symbol": field}
    assert not result["events"] and result["usage"]["model_calls"] == result["usage"]["verification_runs"] == 0
    assert len(result["trace"]) == result["usage"]["probes"] == count
    copy = tmp_path / "check"
    revision.snapshot(copy)
    subprocess.run(["git", "apply", "--no-index", "-"], cwd=copy, input=result["proposal"]["patch"],
                   text=True, timeout=10, check=True)
    artifact = json.loads(revision.file("contract.json"))["artifact"]
    assert set(json.loads((copy / "ci.json").read_text()).values()) == {artifact}
    assert (revision.root / "ci.json").read_text() == "dirty working tree"


def test_rules_have_distinct_unsupported_unknown_and_budget_results(tmp_path):
    prepare(tmp_path, "a")
    revision = Revision(tmp_path / "project")
    start = {"sha": revision.sha}
    logs = Evidence((tmp_path / "logs").glob("*.log"))
    assert rules(revision, Evidence(), start, Budget())["status"] == "unsupported"
    assert rules(revision, logs, start, Budget(max_probes=1))["status"] == "budget_exhausted"
    (tmp_path / "logs/produce.log").write_text('CI-TRANSFER produce {"inventory":{},"complete":false}\n')
    incomplete = rules(revision, logs, start, Budget())
    assert incomplete["status"] == "insufficient_evidence" and "patch" not in incomplete["proposal"]


REVISION = SimpleNamespace(sha="a" * 40)
START = {"sha": REVISION.sha, "symptom": "unavailable", "log": "failed", "diff": "-a\n+b",
         "locations": ["produce"], "requirement": "expected release", "operations": {}}
ANSWER = {"cause": "Incorrect name", "location": "produce",
          "patch": "--- a/ci.json\n+++ b/ci.json\n@@ -1 +1 @@\n-old\n+new\n"}


class Spy:
    def __init__(self, answer):
        self.answer = answer
        self.payloads = []

    def complete(self, messages, max_output, timeout):
        self.payloads.append(json.loads(messages[-1]["content"]))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer, 50


@pytest.mark.parametrize("answer,status", [
    (ANSWER, "proposed"),
    ({"cause": "Possible conflict", "location": "produce", "question": "Which release?"}, "clarification"),
    ({"reason": "Need more data"}, "abstained"),
    (OSError("test"), "provider_error"),
])
def test_one_turn_even_on_failure(answer, status):
    spy = Spy(answer)
    result = oneshot(REVISION, {**START, "expected": "private label"}, Adviser(spy), Budget(max_model_calls=10))
    assert spy.payloads == [START]
    assert result["status"] == status and result["usage"]["model_calls"] == 1
    assert "rejection_code" not in result
    assert len(result["events"]) == 1 and result["events"][0]["phase"] == "oneshot"
    assert result["usage"]["verification_runs"] == 0
    if status == "proposed":
        assert result["proposal"] == {"sha": REVISION.sha, **ANSWER}
    else:
        assert "patch" not in result["proposal"]


@pytest.mark.parametrize("answer,code", [
    (InvalidCompletion(50), "invalid_completion"),
    ({"cause": "No location", "patch": ANSWER["patch"]}, "invalid_schema"),
    ({**ANSWER, "location": "invented"}, "invalid_localization"),
    ({**ANSWER, "question": "Which release?"}, "invalid_schema"),
    ({**ANSWER, "command": "ignored"}, "invalid_schema"),
    ({**ANSWER, "rejection_code": "forged"}, "invalid_schema"),
    ({"reason": "ok", "localization": {"symbol": "x"}}, "invalid_schema"),
    ({"kind": "inspect"}, "invalid_schema"),
    ({"reason": "  "}, "invalid_field"),
    ({**ANSWER, "cause": "x" * 901}, "invalid_field"),
    ({**ANSWER, "patch": "\x00"}, "invalid_field"),
    ({**ANSWER, "cause": "\ud800"}, "invalid_field"),
    ({**ANSWER, "cause": "password=private-marker"}, "invalid_field"),
    ({"cause": "Conflict", "location": "produce", "question": "Which release"}, "invalid_question"),
    ({**ANSWER, "patch": "unstructured"}, "invalid_patch"),
    ({**ANSWER, "patch": ANSWER["patch"] + "Я" * 24000}, "invalid_patch"),
])
def test_one_turn_records_only_safe_rejection_code(answer, code):
    spy = Spy(answer)
    result = oneshot(REVISION, {**START, "expected": "private label"}, Adviser(spy), Budget())
    assert spy.payloads == [START]
    assert result["status"] == "invalid_response" and result["rejection_code"] == code
    assert result["proposal"] == {"sha": REVISION.sha}
    assert result["usage"]["model_calls"] == 1 and result["usage"]["verification_runs"] == 0
    event, = result["events"]
    assert event["phase"] == "oneshot" and event["charged_tokens"] == 50 and "rejection_code" not in event
    if code == "invalid_completion":
        assert event["status"] == "invalid_response" and result["reason"] == "No usable one-shot response"
    else:
        assert event["status"] == "received" and result["reason"] == "Invalid one-shot proposal"
    assert not any(value in repr(result) for value in ("private-marker", "forged", "invented", "unstructured"))


def test_one_shot_redacts_secrets_and_never_uses_another_revision(monkeypatch):
    spy = Spy({"reason": "No evidence"})
    monkeypatch.setenv("CI_AGENT_API_KEY", "synthetic-secret")
    start = {**START, "log": "Authorization: Bearer synthetic-secret"}
    assert oneshot(REVISION, {**start, "sha": "wrong"}, Adviser(spy), Budget())["status"] == "invalid_input"
    exhausted = oneshot(REVISION, start, Adviser(spy), Budget(max_model_calls=0))
    assert exhausted["status"] == "budget_exhausted" and "rejection_code" not in exhausted
    assert spy.payloads == []
    result = oneshot(REVISION, start, Adviser(spy), Budget())
    assert result["status"] == "abstained" and "synthetic-secret" not in repr(spy.payloads)
    assert "synthetic-secret" in start["log"]


def test_one_turn_accepts_partial_explicit_details_without_extracting_the_patch_target():
    packet = {**START, "locations": ["produce", "ci.json"], "stages": ["produce"], "files": ["ci.json"]}
    answer = {**ANSWER, "location": "ci.json", "localization": {"symbol": "build_name"}}
    spy = Spy(answer)
    result = oneshot(REVISION, packet, Adviser(spy), Budget())
    assert result["proposal"] == {"sha": REVISION.sha, **answer}
    assert spy.payloads == [packet]


@pytest.mark.parametrize("details", [
    {}, None, "build_name", {"symbol": "   "}, {"symbol": "\u0000"}, {"symbol": "\ud800"},
    {"symbol": ["build_name"]}, {"symbol": "x" * 257}, {"path": "ci.json"},
    {"stage": "publish"}, {"stage": "ci.json"}, {"file": "produce"}, {"file": "../unknown"},
])
def test_one_turn_rejects_malformed_or_contradictory_localization(details):
    packet = {**START, "locations": ["produce", "publish", "ci.json"],
              "stages": ["produce", "publish"], "files": ["ci.json"]}
    spy = Spy({**ANSWER, "localization": details})
    result = oneshot(REVISION, packet, Adviser(spy), Budget())
    assert result["status"] == "invalid_response" and "localization" not in result["proposal"]
    assert result["rejection_code"] == "invalid_localization"
