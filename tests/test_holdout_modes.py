"""Public-only scripted conversations, including plans, reads and a recorded correction."""
import json

import pytest

from experiments import holdout_modes as modes
from experiments.holdout_scripted import ScriptedTransport


FILES = {"limits.json": b'{"a":1,"z":0}\n'}
START = {"id": "opaque", "instruction": "Inspect", "requirement": "z must equal one",
         "failure": "wrong value\nexpected 1", "source_modes": {"limits.json": "0644"}}
PATCH = '--- a/limits.json\n+++ b/limits.json\n@@ -1 +1 @@\n-{"a":1,"z":0}\n+{"a":1,"z":1}\n'
FINAL = {"location": "limits.json", "cause": "z is zero", "patch": PATCH,
         "evidence": [{"id": "L", "line": 2}, {"id": "S1", "line": 1}]}
READ = {"kind": "inspect", "source": "limits.json", "item": '"z":0'}
LIMITS = {"max_probes": 4, "max_model_calls": 5, "max_tokens": 64000}
STOP = {"reason": "No conclusive evidence"}
PLAN = {"kind": "plan", "version": 1,
        "probes": [{"id": "z", "op": "mentions", "source": "limits.json", "item": '"z":0'},
                   {"id": "a", "op": "mentions", "source": "limits.json", "item": '"a":1'}],
        "hypotheses": [
            {"id": "hz", "cause": "z is zero", "location": "limits.json",
             "predictions": {"z": ["yes"]}, "required": ["z"]},
            {"id": "ha", "cause": "a is one, z is not zero", "location": "limits.json",
             "predictions": {"z": ["no"], "a": ["yes"]}, "required": ["a"]}]}


class Recording:
    """Recorded responses on this non-holdout example, with synthetic token counters."""
    model = "recorded"

    def __init__(self, *turns):
        self.turns = iter(turns)
        self.calls = []

    def complete(self, messages, max_output, timeout):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert 32 <= max_output <= 2048 and 0 < timeout <= 30
        self.calls.append(json.loads(messages[-1]["content"]))
        return next(self.turns), 17


def run(mode, transport, limits=None, files=FILES):
    return modes.run_mode(mode, START, files, transport, LIMITS | (limits or {}))


@pytest.mark.parametrize("mode", modes.MODES)
def test_recorded_trajectory_uses_common_start_and_real_selector(mode):
    turns = [FINAL] if mode == "B" else [READ if mode == "C" else PLAN, FINAL]
    tape = Recording(*turns)
    report = run(mode, tape)
    assert report["status"] == "proposed" and report["proposal"]["patch"] == PATCH
    assert report["usage"]["charged_tokens"] == len(turns) * 17
    assert report["evidence"][1]["quote"] == '{"a":1,"z":0}'
    assert all(call["start"] == modes.start_packet(START, FILES) for call in tape.calls)
    assert report["usage"]["probes"] == {"B": 0, "D-fixed": 2}.get(mode, 1)
    if mode.startswith("D"):
        first = report["trace"][0]
        assert first["operation"]["item"] == ('"a":1' if mode == "D-fixed" else '"z":0')
        assert report["trace"][-1]["after"] == ["hz"]
        assert report["trace"][-1]["separated_pairs"] == 1
        assert all("confirmed" not in msg for msg in tape.calls)
        matched = tape.calls[-1]["matched_evidence"]
        assert matched == json.loads(json.dumps(report["matched_evidence"]))
        assert matched["hypothesis"]["location"] == "limits.json"
        assert set(matched["references"]) == set(matched["hypothesis"]["required"])
        assert list(matched["references"].values()) == [report["trace"][-1]["observation"]]
    assert len(tape.calls) == len(turns)


@pytest.mark.parametrize("mode", modes.MODES)
def test_scripted_probes_do_not_masquerade_as_solutions(mode):
    result = run(mode, ScriptedTransport())
    assert result["status"] == "abstained"
    assert set(result["proposal"]) == {"reason"}
    assert result["usage"]["probes"] == int(mode != "B")
    assert result["usage"]["model_calls"] == 1 + int(mode != "B")
    assert all(e["reported_tokens"] is None for e in result["events"])
    assert result["usage"]["charged_tokens"] == sum(e["max_output"] + e["prompt_bound"]
                                                   for e in result["events"])


def test_no_memory_forgets_after_a_refuted_plan_but_d_stops_on_repetition():
    bad = dict(PLAN, hypotheses=[PLAN["hypotheses"][1]])
    # Make the false prediction a required probe; the hypothesis is rejected.
    bad = dict(bad, hypotheses=[dict(bad["hypotheses"][0], required=["z"])])
    remembered = Recording(bad, bad)
    forgotten = Recording(bad, bad, STOP)
    left = run("D", remembered)
    right = run("D-no-memory", forgotten)
    assert left["usage"]["probes"] == 1 and left["status"] == "insufficient_evidence"
    assert right["usage"]["probes"] == 2 and right["status"] == "abstained"
    assert remembered.calls[1]["rejected"] and "known" not in forgotten.calls[1]
    assert "history" in forgotten.calls[1]


def test_b_cannot_inspect_and_c_quotes_only_displayed_lines():
    assert run("B", Recording(READ))["status"] == "invalid_response"
    proposal = dict(FINAL, evidence=[{"id": "E1", "line": 1}])
    assert run("C", Recording(proposal))["status"] == "invalid_response"
    assert run("C", Recording(READ, proposal))["status"] == "proposed"
    assert run("C", Recording(READ, READ))["status"] == "insufficient_evidence"
    lines = {"limits.json": b'x\n' * 24 + b'last\n'}
    proposal = dict(FINAL, evidence=[{"id": "E1", "line": 25}])
    assert run("C", Recording(READ, proposal), files=lines)["status"] == "invalid_response"
    tail = {"kind": "inspect", "source": "limits.json", "start": 25}
    assert run("C", Recording(tail, proposal), files=lines)["evidence"][0]["quote"] == "last"


@pytest.mark.parametrize("change", [{"source": "../outside"}, {"source": ".git/HEAD"}, {"item": ""},
                                    {"item": "x\ny"}, {"item": "x" * 121}, {"tool": "exec"}])
def test_bad_capabilities_fail_before_read(change):
    altered = PLAN["probes"][0] | change
    for mode, turn in [("C", READ | change), ("D", PLAN | {"probes": [altered, PLAN["probes"][1]]})]:
        result = run(mode, Recording(turn))
        assert not result["usage"]["probes"] and result["status"] == "invalid_response"


@pytest.mark.parametrize("edits", [{"location": "../outside"}, {"cause": "  "}, {"evidence": []},
                                   {"evidence": [{"id": "L", "line": True}]},
                                   {"evidence": [{"id": "S1", "line": 99}]}, {"question": "also?"}])
def test_invalid_answers_do_not_reach_evaluator(edits):
    result = run("B", Recording(FINAL | edits))
    assert result["status"] == "invalid_response" and result["proposal"] is None


def test_questions_and_retry_require_unambiguous_visible_evidence():
    base = {k: v for k, v in FINAL.items() if k != "patch"}
    retry = dict(signal="expected 1", when="after the service is available", max_retries=1)
    assert run("C", Recording(dict(base, retry=retry)))["proposal"]["retry"] == retry
    assert run("B", Recording(dict(base, question="One or zero?")))["proposal"]["question"] == "One or zero?"
    for change in ({"signal": "expected"}, {"signal": "wrong value"}, {"max_retries": True}):
        assert run("C", Recording(dict(base, retry=retry | change)))["status"] == "invalid_response"


@pytest.mark.parametrize("data", [b'binary\0', b'\xff', b'token=secret_marker\n'])
def test_unreadable_or_redacted_absence_is_unknown_not_a_refutation(data):
    tape = Recording(PLAN, STOP)
    result = run("D", tape, files={"limits.json": data})
    assert result["observations"]["E1"]["value"] is None
    assert result["trace"][0]["after"] == result["trace"][0]["before"]
    assert "secret_marker" not in repr(tape.calls) and "secret_marker" not in repr(result)


def test_preflight_caps_and_last_read_confirmation():
    for kwargs in ({"max_tokens": 12}, {"max_model_calls": 0}, {"seconds": 0}):
        result = run("B", Recording(), limits=kwargs)
        assert not result["usage"]["model_calls"] and result["status"] == "budget_exhausted"
    assert run("D", Recording(PLAN, FINAL), {"max_probes": 1})["status"] == "proposed"
    assert run("D-fixed", Recording(PLAN), {"max_probes": 1})["status"] == "budget_exhausted"
    assert run("C", Recording(READ), {"max_model_calls": 1})["status"] == "budget_exhausted"


def test_public_packet_is_strict_and_not_ranked_by_diagnostic():
    paths = {"x": b"short", "a": ("л" * 5000).encode()}
    req = dict(START, source_modes={"x": "0644", "a": "0755"})
    first = modes.start_packet(req, paths)
    second = modes.start_packet(dict(req, failure="x broke"), dict(reversed(list(paths.items()))))
    assert first["excerpts"] == second["excerpts"]
    assert first["excerpts"]["S1"]["path"] == "a"
    assert len(first["excerpts"]["S1"]["text"].encode()) <= 3072 and first["excerpts"]["S1"]["truncated"]
    for change in ({"diagnosis": "hidden"}, {"source_modes": {"x": "0644"}}, {"failure": "token=test"}):
        with pytest.raises(ValueError):
            modes.start_packet(req | change, paths)


@pytest.mark.parametrize("item", ["redacted", "prefix", "secret_marker", "absent"])
def test_modified_line_cannot_be_a_witness_even_for_its_unmasked_part(item):
    files = {"limits.json": b"prefix token=secret_marker\nunchanged\n"}
    tape = Recording(dict(READ, item=item), STOP)
    result = run("C", tape, files=files)
    obs = result["observations"]["E1"]
    assert obs["value"] is None
    for excerpt in (obs, tape.calls[0]["start"]["excerpts"]["S1"]):
        assert excerpt["truncated"] and excerpt["text"] == "2: unchanged"
    invalid = dict(FINAL, evidence=[{"id": "S1", "line": 1}])
    assert run("B", Recording(invalid), files=files)["status"] == "invalid_response"


def test_skip_generated_placeholder_but_find_a_real_literal_later():
    files = {"limits.json": b"token=secret_marker\n" + b"padding\n" * 25 + b"real redacted word\n"}
    tape = Recording(dict(READ, item="redacted"), dict(FINAL, evidence=[{"id": "E1", "line": 27}]))
    result = run("C", tape, files=files)
    assert result["observations"]["E1"]["value"] == "yes"
    assert result["evidence"][0]["quote"] == "real redacted word"
    assert "secret_marker" not in repr(tape.calls)


def test_cleaning_across_lines_does_not_shift_citation_numbers(monkeypatch):
    monkeypatch.setenv("CI_AGENT_API_KEY", "multiline\nsecret_marker")
    files = {"limits.json": b"keep\nmultiline\nsecret_marker\nafter\n"}
    result = run("C", Recording(dict(READ, item="after"), STOP), files=files)
    obs = result["observations"]["E1"]
    assert obs["truncated"] and obs["value"] == "yes"
    assert obs["text"] == "4: after"  # two lines of leading context were both hidden
    assert modes.start_packet(START, files)["excerpts"]["S1"]["text"] == "1: keep\n4: after"
    assert modes._read(files, dict(READ, item="redacted"))["value"] is None


PLANNED = ("D", "D-fixed", "D-no-memory")
QUESTION = {"location": "limits.json", "cause": "The requirement and observed test disagree",
            "question": "Should the limit be zero or one?", "evidence": [{"id": "L", "line": 2}]}


@pytest.mark.parametrize("mode", PLANNED)
def test_direct_clarification_is_one_turn_without_a_plan_or_reads(mode):
    conflict = dict(START, requirement="z must equal zero")
    tape = Recording(QUESTION)
    report = modes.run_mode(mode, conflict, FILES, tape, LIMITS)
    assert report["status"] == "proposed" and report["proposal"]["question"] == QUESTION["question"]
    assert report["evidence"] == [{"id": "L", "line": 2, "path": None, "quote": "expected 1"}]
    assert [turn["phase"] for turn in tape.calls] == ["plan"]
    assert report["usage"]["model_calls"] == 1 and not report["usage"]["probes"]
    assert not report["plans"] and "matched_evidence" not in report


@pytest.mark.parametrize("change", [
    {"cause": ""}, {"question": "   "}, {"question": "?"}, {"question": "Use one."},
    {"location": "absent.txt"}, {"evidence": [{"id": "L", "line": False}]},
    {"evidence": [{"id": "L", "line": 3}]}, {"evidence": [{"id": "S1", "line": 1}]},
    {"evidence": [{"id": "E1", "line": 1}]}, {"patch": PATCH}, {"retry": {}}, {"reason": "other"},
])
def test_direct_question_does_not_bypass_schema_or_visible_log_citation(change):
    report = run("D", Recording(QUESTION | change))
    assert report["status"] == "invalid_response" and report["proposal"] is None
    assert not report["usage"]["probes"]


def test_replan_can_ask_using_real_prior_history():
    refuted = dict(PLAN, hypotheses=[dict(PLAN["hypotheses"][1], required=["z"])])
    question = dict(QUESTION, evidence=[*QUESTION["evidence"], {"id": "E1", "line": 1}])
    tape = Recording(refuted, question)
    result = run("D", tape)
    assert [call["phase"] for call in tape.calls] == ["plan", "plan"]
    assert len(result["plans"]) == 1 and result["status"] == "proposed"
    assert result["evidence"][1]["quote"] == '{"a":1,"z":0}'


def test_plan_never_accepts_an_edit_or_retry_as_an_early_question():
    retry = dict(QUESTION, retry={"signal": "expected 1", "when": "after recovery", "max_retries": 1})
    retry.pop("question")
    for unsafe in (FINAL, retry):
        assert run("D", Recording(unsafe))["status"] == "invalid_response"
    assert run("D", Recording(PLAN, retry))["status"] == "proposed"
    retry["evidence"] = [{"id": "S1", "line": 1}]
    assert run("D", Recording(PLAN, retry))["status"] == "invalid_response"


@pytest.mark.parametrize("mode", PLANNED)
def test_matching_literal_alone_cannot_support_a_patch_or_uncited_question(mode):
    for unsupported in (dict(FINAL, evidence=[{"id": "L", "line": 2}]),
                        dict(QUESTION, evidence=[{"id": "S1", "line": 1}])):
        report = run(mode, Recording(PLAN, unsupported))
        assert report["status"] == "invalid_response" and report["proposal"] is None
        assert report["matched_evidence"]["hypothesis"]["key"] == "hz"


@pytest.mark.parametrize("mode", PLANNED)
def test_relocation_needs_actual_lines_of_new_file_and_preserves_original_plan(mode):
    files = FILES | {"other.txt": b"unchanged\n" * 24 + b"bad\n"}
    start = dict(START, source_modes=dict.fromkeys(files, "0644"))
    answer = dict(FINAL, location="other.txt", cause="The failing limit is set by the other file",
                  patch="--- a/other.txt\n+++ b/other.txt\n@@ -25 +25 @@\n-bad\n+good\n")
    for refs in (FINAL["evidence"], [{"id": "S2", "line": 25}], [{"id": "E1", "line": 1}]):
        tape = Recording(PLAN, dict(answer, evidence=refs))
        assert modes.run_mode(mode, start, files, tape, LIMITS)["status"] == "invalid_response"
    read = {"kind": "inspect", "source": "other.txt", "start": 25}
    obs_id = "E3" if mode == "D-fixed" else "E2"
    tape = Recording(PLAN, read, dict(answer, evidence=[{"id": obs_id, "line": 25}]))
    report = modes.run_mode(mode, start, files, tape, LIMITS)
    assert report["status"] == "proposed" and report["proposal"]["location"] == "other.txt"
    assert report["evidence"][0]["quote"] == "bad"
    assert report["plans"][0]["hypotheses"][0]["location"] == "limits.json"
    assert report["matched_evidence"]["hypothesis"]["location"] == "limits.json"
    assert tape.calls[-1]["matched_evidence"] == tape.calls[-2]["matched_evidence"]


def test_relocated_question_needs_file_and_log_but_same_file_can_use_just_log():
    assert run("D", Recording(PLAN, QUESTION))["status"] == "proposed"
    files = FILES | {"other.txt": b"alternative"}
    start = dict(START, source_modes=dict.fromkeys(files, "0644"))
    question = dict(QUESTION, location="other.txt")
    assert modes.run_mode("D", start, files, Recording(PLAN, question), LIMITS)["status"] == "invalid_response"
    question["evidence"] = [*QUESTION["evidence"], {"id": "S2", "line": 1}]
    assert modes.run_mode("D", start, files, Recording(PLAN, question), LIMITS)["status"] == "proposed"


def test_references_map_each_required_observation_including_known_absence():
    probes = [PLAN["probes"][0], dict(PLAN["probes"][1], item="not present")]
    h = dict(PLAN["hypotheses"][0], predictions={"z": ["yes"], "a": ["no"]}, required=["a", "z"])
    tape = Recording(dict(PLAN, probes=probes, hypotheses=[h]), STOP)
    result = run("D", tape)
    matched = tape.calls[-1]["matched_evidence"]
    assert result["status"] == "abstained" and result["proposal"] == STOP
    assert len(matched["references"]) == 2
    for key, ref in matched["references"].items():
        observation = tape.calls[-1]["history"][ref]
        assert observation["operation"] == result["plans"][0]["probes"][key]
        assert [observation["value"]] == matched["hypothesis"]["predictions"][key]
