import io
import json
import sys
import urllib.request
from copy import deepcopy

import pytest

from ci_agent.adviser import Adviser, ChatCompletions, InvalidCompletion
from ci_agent.investigation import Budget
from ci_agent.observations import read_json
from ci_agent.open_investigation import Replay
from ci_agent.open_plan import parse_plan, request_plan
from ci_agent.open_sources import Evidence
from ci_agent.selection import Fact, Probe, compare, confirmed, select
from experiments import plan_transfer as demo


@pytest.fixture
def reply():
    return read_json(demo.REPLAY)[0]


@pytest.fixture
def inputs():
    operations, _ = demo.catalogue("service-2.0.jar")
    return {"operations": operations, "locations": demo.STAGES}


@pytest.mark.parametrize("bad", [
    {"kind": "inspect"}, {"version": True}, {"version": 2}, {"probes": []},
    {"hypotheses": []}, {"extra": "should not be ignored"}, {"probes": [None]},
])
def test_bad_envelope_rejected(reply, inputs, bad):
    with pytest.raises(ValueError):
        parse_plan({**reply, **bad}, **inputs)


@pytest.mark.parametrize("section,bad", [
    ("probes", {"id": "q2"}), ("probes", {"op": "shell"}), ("probes", {"seconds": 0.1}),
    ("probes", {"source": "other-job"}), ("probes", {"item": "../other"}),
    ("probes", {"op": ["contains"]}), ("hypotheses", {"id": "q1"}),
    ("hypotheses", {"location": "guessed"}), ("hypotheses", {"cause": "  "}),
    ("hypotheses", {"predictions": {"q1": ["maybe"]}}),
    ("hypotheses", {"predictions": {"q1": ["yes", "no"], "q2": ["yes"]}}),
    ("hypotheses", {"required": ["q5"]}), ("hypotheses", {"required": []}),
    ("hypotheses", {"required": [["q1"]]}),
])
def test_bad_operation_or_hypothesis_invalidates_the_whole_plan(reply, inputs, section, bad):
    reply[section][0].update(bad)
    with pytest.raises(ValueError):
        parse_plan(reply, **inputs)


def test_aliases_and_paraphrases_do_not_inflate_score(reply, inputs):
    duplicate = deepcopy(reply["hypotheses"][0])
    duplicate.update(id="new", cause="The build output is missing.", required=["q2", "alias"])
    duplicate["predictions"]["alias"] = duplicate["predictions"].pop("q1")
    reply["hypotheses"].append(duplicate)
    reply["probes"].append({**reply["probes"][0], "id": "alias"})
    reply["probes"].reverse()
    plan = parse_plan(reply, **inputs)
    assert len(plan.hypotheses) == 3 and plan.probes == ("produce", "publish", "receive", "consume_name", "copies")
    duplicate["predictions"]["q1"] = ["yes"]
    with pytest.raises(ValueError, match="conflicting"):
        parse_plan(reply, **inputs)


@pytest.mark.parametrize("answer", ["yes", "no"])
def test_missing_copy_cannot_have_a_predicted_digest_comparison(reply, inputs, answer):
    reply["hypotheses"][0]["predictions"]["q5"] = [answer]
    reply["hypotheses"][0]["required"].append("q5")
    with pytest.raises(ValueError, match="same_bytes"):
        parse_plan(reply, **inputs)


def test_digest_prediction_adds_both_prerequisites_and_requires_a_comparison(reply, inputs):
    row = reply["hypotheses"][2]
    row.update(predictions={"q5": ["yes"]}, required=["q5"])
    plan = parse_plan(reply, **inputs)
    assert plan.hypotheses[-1].predictions == {"publish": ("yes",), "receive": ("yes",), "copies": ("yes",)}
    assert not compare(plan.hypotheses[-1:], {"publish": Fact("no", "E1")})[0]
    row.update(predictions={"q2": ["yes"], "q5": ["yes"]}, required=["q2"])
    with pytest.raises(ValueError, match="same_bytes"):
        parse_plan(reply, **inputs)


def test_unreadable_inventory_is_unknown_and_scoped_to_one_reader(tmp_path, inputs):
    log = tmp_path / "publish.log"
    log.write_text("CI-TRANSFER publish {")
    evidence = Evidence([log])
    read = demo.fixture_reader(None, evidence)
    operations = inputs["operations"]
    assert read(operations["publish"]).value is None
    log.write_text('CI-TRANSFER publish {"inventory":{}}')
    assert read(operations["publish"]).value is None
    assert read(operations["copies"]).value is None
    assert demo.fixture_reader(None, evidence)(operations["publish"]).value == "no"


def test_known_fact_and_new_required_check():
    operations = {"published": {"op": "contains", "source": "job.publish", "item": "jar"},
                  "built": {"op": "contains", "source": "job.build", "item": "jar"},
                  "name": {"op": "equals", "source": "ci.json", "item": "jar", "path": "publish_name"}}
    reply = {"kind": "plan", "version": 1,
             "probes": [{"id": f"q{i}", **op} for i, op in enumerate(operations.values())],
             "hypotheses": [
                 {"id": "h1", "location": "job.build", "cause": "Missing build product.",
                  "predictions": {"q0": ["no"], "q1": ["no"]}, "required": ["q0", "q1"]},
                 {"id": "h2", "location": "job.publish", "cause": "Publisher expects the wrong name.",
                  "predictions": {"q0": ["no"], "q1": ["yes"], "q2": ["no"]}, "required": ["q0", "q1", "q2"]},
             ]}
    plan = parse_plan(reply, operations=operations, locations=["job.build", "job.publish"])
    probes = [Probe(k, 1) for k in plan.probes]
    facts = {"published": Fact("no", "E1")}

    def choose():
        active, _ = compare(plan.hypotheses, facts)
        return select(probes, active, facts, policy="adaptive", remaining_seconds=10, remaining_probes=4)

    assert [(c.probe.key, c.separated_pairs) for c in choose().candidates] == [("built", 1), ("name", 0)]
    facts["built"] = Fact("yes", "E2")
    assert choose().chosen.probe.key == "name"
    h2 = plan.hypotheses[1]
    assert not confirmed(h2, {**facts, "name": Fact(None, "E3")})
    assert confirmed(h2, {**facts, "name": Fact("no", "E3")})
    assert compare(plan.hypotheses, {**facts, "name": Fact("yes", "E3")})[0] == []


@pytest.mark.parametrize("malformed", [False, True])
def test_plan_prompt_feedback_and_charged_retry(reply, inputs, malformed):
    requests = []

    class Model:
        def complete(self, messages, max_output, timeout):
            assert "predictions" in messages[0]["content"] and "required" in messages[0]["content"]
            assert "service-2.0.jar" not in messages[0]["content"]
            assert max_output == 3072 and timeout > 0
            requests.append(json.loads(messages[1]["content"]))
            if len(requests) == 1:
                if malformed:
                    raise InvalidCompletion(47)
                return {**reply, "version": 0}, 47
            return reply, 63

    budget = Budget(max_tokens=16000)
    plan, events = request_plan(Adviser(Model()), **inputs, symptom="Missing", budget=budget,
                                facts={"publish": Fact(None, "E1")})
    assert plan and [e["status"] for e in events] == ["invalid_response", "received"]
    first, second = requests
    assert first["operations"] == inputs["operations"] and first["facts"]["publish"]["value"] is None
    assert first["symptom"] == "Missing" and "feedback" not in first
    assert second["feedback"] and second["remaining"]["tokens"] == 16000 - 47
    assert budget.model_calls == 2 and budget.charged_tokens == 110 and budget.probes == 0


def test_abstain_reject_and_stop_at_budget(reply, inputs):
    stop = {"kind": "stop", "version": 1, "reason": "No matching evidence"}

    def ask(turns, budget):
        plan, events = request_plan(Adviser(Replay(turns)), **inputs, symptom="Missing", facts={}, budget=budget)
        assert plan is None and budget.probes == 0
        return [e["status"] for e in events]

    assert ask([stop], Budget()) == ["insufficient_evidence"]
    assert ask([reply], Budget(max_tokens=1)) == ["budget_exhausted"]
    assert ask([{}, reply], Budget(max_model_calls=1)) == ["invalid_response", "budget_exhausted"]
    assert ask([{}, {}, reply], Budget(max_model_calls=5, max_tokens=20000)) == ["invalid_response"] * 2


def test_deepseek_wire_format_and_invalid_response_retry(monkeypatch, reply, inputs):
    sent = []

    def complete(self, request, timeout):
        body = json.loads(request.data)
        assert body["response_format"] == {"type": "json_object"}
        assert body["max_tokens"] == 3072 and "max_completion_tokens" not in body
        assert body["thinking"] == {"type": "disabled"}
        sent.append(json.loads(body["messages"][1]["content"]))
        content = "broken" if len(sent) == 1 else json.dumps(reply)
        envelope = {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 91}}
        return io.BytesIO(json.dumps(envelope).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", complete)
    budget = Budget(max_tokens=16000)
    adviser = Adviser(ChatCompletions("https://api.deepseek.com", "deepseek-flash"))
    plan, events = request_plan(adviser, **inputs, symptom="Missing", facts={}, budget=budget)
    assert plan and len(plan.hypotheses) == 3 and budget.charged_tokens == 182
    assert len(sent) == 2 and sent[-1]["feedback"] == events[0]["feedback"]
    assert [e["status"] for e in events] == ["invalid_response", "received"]


def test_one_plan_on_three_revisions_and_two_policies(tmp_path, monkeypatch):
    folder = tmp_path / "pilot"
    monkeypatch.setattr(sys, "argv", ["plan_transfer", "--out", str(folder)])
    assert demo.main() == 0
    report = read_json(folder / "plan.json")
    assert report["provider"] == "replay" and report["usage"]["model_calls"] == 1
    rows = read_json(folder / "summary.json")
    assert len(rows) == 6 and all(r["status"] == "supported_by_plan" for r in rows)
    assert [r["location"] for r in rows] == ["produce"] * 2 + ["publish"] * 2 + ["consume"] * 2
    assert [len(r["probes"]) for r in rows] == [2, 2, 2, 2, 4, 5]
    for row in rows:
        rec = read_json(folder / row["incident"] / (row["policy"] + ".json"))
        first = rec["trace"][0]
        assert first["scores"]["produce"] == 1 and first["scores"]["publish"] == 2
        assert first["probe"] == ("publish" if row["policy"] == "adaptive" else "produce")


def test_invalid_plan_does_not_prepare_or_read_an_incident(tmp_path, monkeypatch):
    folder = tmp_path / "pilot"
    invalid = tmp_path / "invalid.json"
    invalid.write_text("[{}, {}]")
    monkeypatch.setattr(sys, "argv", ["plan_transfer", "--out", str(folder), "--replay", str(invalid)])
    assert demo.main() == 2
    assert list(folder.iterdir()) == [folder / "plan.json"]
    assert read_json(folder / "plan.json")["plan"] is None


def test_refuted_plan_and_missing_data_are_distinct(tmp_path, reply, inputs):
    demo.prepare(tmp_path, "c")
    reply["hypotheses"] = reply["hypotheses"][:1]
    plan = parse_plan(reply, **inputs)
    operations, costs = demo.catalogue("service-2.0.jar")
    result = demo.evaluate(tmp_path, plan, operations, costs, "adaptive")
    assert result["status"] == "no_supported_hypothesis" and not result["open"]
    for path in (tmp_path / "logs").glob("*.log"):
        path.unlink()
    result = demo.evaluate(tmp_path, plan, operations, costs, "adaptive")
    assert result["status"] == "insufficient_evidence" and result["open"] == ["h1"]
    assert result["location"] is None and not result["rejected"]


@pytest.fixture
def keyed(reply, inputs):
    probes = []
    for row in reply["probes"]:
        op = {k: v for k, v in row.items() if k != "id"}
        key, = [name for name, spec in inputs["operations"].items() if spec == op]
        probes.append({"id": row["id"], "key": key})
    return {**deepcopy(reply), "version": 2, "probes": probes}


def test_keyed_and_inline_plans_give_identical_hypotheses_and_order(keyed, reply, inputs):
    keyed["probes"].reverse()
    before = deepcopy(keyed)
    actual = parse_plan(keyed, **inputs)
    assert actual == parse_plan(reply, **inputs)
    assert keyed == before and not any("key" in row for row in reply["probes"])
    # Referring to a comparison by key cannot bypass its source prerequisites.
    row = keyed["hypotheses"][-1]
    row.update(required=["q5"], predictions={"q5": ["no"]})
    assert parse_plan(keyed, **inputs).hypotheses[-1].predictions == {
        "copies": ("no",), "publish": ("yes",), "receive": ("yes",)}
    row["predictions"]["q2"] = ["no"]
    with pytest.raises(ValueError, match="same_bytes"):
        parse_plan(keyed, **inputs)


def test_key_is_an_exact_opaque_string_not_a_local_identifier():
    test_name = "Module.Class#" + "x" * 460 + " [пример 2:  a.b]"
    key = "passed:results:" + test_name
    inputs = {"operations": {key: {"op": "passed", "source": "results", "item": test_name}},
              "locations": ["module.py"]}
    data = {"kind": "plan", "version": 2, "probes": [{"id": "p", "key": key}],
            "hypotheses": [{"id": "h", "cause": "Broken output", "location": "module.py",
                            "predictions": {"p": ["no"]}, "required": ["p"]}]}
    plan = parse_plan(data, **inputs)
    assert plan.probes == (key,) and plan.hypotheses[0].required == (key,)
    assert plan.hypotheses[0].predictions == {key: ("no",)}
    for changed in (key.upper(), key.replace("  ", " "), key + " ", key[:48]):
        data["probes"][0]["key"] = changed
        with pytest.raises(ValueError, match="exact key"):
            parse_plan(data, **inputs)


@pytest.mark.parametrize("change", [
    {"key": None}, {"key": False}, {"key": ["produce"]}, {"key": {}}, {"key": ""},
    {"key": "publish"}, {"key": "not_registered"}, {"source": "produce"}, {"op": "contains"},
    {"item": "jar"}, {"argv": ["command"]}, {"seconds": 0.1}, {"id": "q2"}, {"id": "h1"},
    {"id": "publish"}, {"id": "p" * 49},
])
def test_bad_key_or_mixed_operation_rejected(keyed, inputs, change):
    keyed["probes"][0].update(change)
    with pytest.raises(ValueError):
        parse_plan(keyed, **inputs)


@pytest.mark.parametrize("change", [
    {"version": 1}, {"version": 2.0}, {"version": "2"}, {"version": True}, {"version": 3},
    {"probes": [{"id": "a"}]}, {"probes": [{"key": "produce"}]},
    {"probes": [{}] * 17}, {"hypotheses": [{}] * 9},
])
def test_keyed_envelope_keeps_strict_versions_and_limits(keyed, inputs, change):
    with pytest.raises(ValueError):
        parse_plan(keyed | change, **inputs)


def test_keyed_plans_cannot_mix_alias_namespaces_or_bypass_catalogue(keyed, reply, inputs):
    with pytest.raises(ValueError):
        parse_plan(keyed | {"probes": [*keyed["probes"][:-1], reply["probes"][-1]]}, **inputs)
    with pytest.raises(ValueError):
        parse_plan(reply | {"probes": [*reply["probes"][:-1], keyed["probes"][-1]]}, **inputs)
    duplicate = {"duplicate": inputs["operations"]["produce"]}
    with pytest.raises(ValueError, match="Duplicate operation"):
        parse_plan(keyed, operations=inputs["operations"] | duplicate, locations=inputs["locations"])
    row = keyed["hypotheses"][0]
    row.update(predictions={"produce": ["no"]}, required=["produce"])
    with pytest.raises(ValueError, match="probe IDs"):
        parse_plan(keyed, **inputs)


def test_key_feedback_retries_once_charges_both_and_never_echoes_bad_key(keyed, inputs):
    requests = []
    invalid = deepcopy(keyed)
    invalid["probes"][0]["key"] = "untrusted model text"

    class Model:
        def complete(self, messages, max_output, timeout):
            prompt = messages[0]["content"]
            assert '"version":2' in prompt and '"key"' in prompt
            assert 'failure/error is "no"' in prompt and "suspected origin" in prompt
            requests.append(json.loads(messages[1]["content"]))
            return (invalid if len(requests) == 1 else keyed), 41

    budget = Budget(max_tokens=16000)
    parsed, events = request_plan(Adviser(Model()), **inputs, symptom="Failed", budget=budget, facts={})
    assert parsed == parse_plan(keyed, **inputs)
    assert [e["status"] for e in events] == ["invalid_response", "received"]
    assert budget.charged_tokens == 82 and budget.model_calls == 2 and budget.probes == 0
    assert "feedback" not in requests[0] and requests[1]["feedback"] == events[0]["feedback"]
    assert "exact key" in requests[1]["feedback"] and "untrusted model text" not in str(requests[1])
    assert requests[0]["operations"] == requests[1]["operations"] == inputs["operations"]

    budget = Budget(max_tokens=32000, max_model_calls=5)
    plan, events = request_plan(Adviser(Replay([invalid, invalid, keyed])), **inputs, symptom="Failed",
                                budget=budget, facts={})
    assert plan is None and [e["status"] for e in events] == ["invalid_response"] * 2
    assert budget.model_calls == 2 and not budget.probes


@pytest.mark.parametrize("version", [1, 2])
def test_stop_uses_strict_envelope_and_preserves_legacy_replay(version, inputs):
    stop = {"kind": "stop", "version": version, "reason": "No evidence"}
    plan, events = request_plan(Adviser(Replay([stop | {"probes": []}, stop])), **inputs,
                                symptom="Missing", budget=Budget(max_tokens=20000), facts={})
    assert plan is None and [e["status"] for e in events] == ["invalid_response", "insufficient_evidence"]
    assert events[1]["reason"] == stop["reason"]
