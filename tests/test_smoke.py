"""Small synthetic cohort: bind admission, isolated reads and detached responses."""
import json

import pytest

from experiments import admission, smoke


@pytest.fixture
def study(monkeypatch):
    cases, trials, results = {}, {}, []
    for key, code in (("config-case", "b" * 32), ("question-case", "a" * 32)):
        row = dict(id=key, source="bench", family="internal-only", category="private-label")
        case = dict(row, path="settings.json", diagnosis='secret "cause"', scope="secret scope",
                    action="Choose left or right?", local_failure="invalid size")
        original = {"settings.json": (0o644, b'{"value":1}'), "tests.txt": (0o644, b"unit")}
        programs = {"check.py": "public program body"}
        reference = {}
        if key == "config-case":
            reference = original | {"settings.json": (0o644, b'{"value":2}')}
            case.update(outcome="repair", field=["value"], hidden_failure="wrong value")
            programs["hidden.py"] = "private program body"
        else:
            case.update(outcome="clarification", required_terms=["left", "right"])
        trials[key] = admission.Trial(row, case, original, reference, programs, {})
        cases[key] = dict(code=code, requirement="Choose a size", failure="invalid size", files=list(original))
        first = dict(phase="bad", script="check.py", state="failed", matched=True, output="invalid size\n")
        results.append({"id": key, "checks": [first]})
    plan = dict(version=1, code_sha256="0" * 64, admission_sha256="1" * 64, cases=cases,
                diagnostics={"config-case": "wrong value"})
    report = dict(ready=True, results=results, lock_sha256="1" * 64, environment={})
    events = []

    def probe(packet, tokens):
        request = json.loads(packet["request.json"])
        assert set(request) == {"id", "instruction", "requirement", "failure", "source_modes"}
        assert request["source_modes"] == {"settings.json": "0644", "tests.txt": "0644"}
        assert packet["src/settings.json"] == b'{"value":1}'
        assert not any(token.encode() in data for data in packet.values() for token in tokens)
        events.append("read")
        return {"read_only": True, "private_unreachable": True, "network_isolated": True,
                "files": len(packet), "canaries": len(tokens), "contents_sha256": smoke._sha(packet["request.json"])}

    def check(root, spec, timeout):
        events.append("score")
        value = json.loads((root / "settings.json").read_text())["value"]
        return {"state": "passed" if value == 2 else "failed", "output": "wrong value\n"}

    monkeypatch.setattr(admission, "run_check", check)
    monkeypatch.setattr(smoke.isolation, "probe", probe)
    monkeypatch.setattr(smoke, "code_digest", lambda: "0" * 64)
    return plan, report, trials, events


def test_private_replay_is_complete_ordered_and_deterministic(study):
    plan, admission_report, trials, events = study
    report = smoke._exercise(plan, admission_report, trials)
    assert report["ok"] and report["matched"] == 2 and report["controls"].keys() == smoke.CONTROLS
    assert report["statuses"] == {"review": 1, "accepted": 1}
    assert [r["code"] for r in report["results"]] == ["a" * 32, "b" * 32]
    assert events == ["read", "read", "score", "score", "score"]
    assert report == smoke._exercise(plan, admission_report, trials)
    for private in ("secret", "private program", "question-case", "internal-only", "wrong value"):
        assert private not in json.dumps(report)


@pytest.mark.parametrize("text", ['secret "cause"', "Choose left or right?", "prefix internal-only",
                                  "private-label", "config-case", "token=abc", "private program body",
                                  '{"value":2}'])
def test_public_text_rejects_leaks_before_worker_start(study, text):
    plan, report, trials, events = study
    spec = dict(plan["cases"]["config-case"], requirement=text)
    with pytest.raises(ValueError):
        smoke._probe(trials["config-case"], spec, report["results"][0]["checks"][0])
    assert not events


@pytest.mark.parametrize("bad", [{"failure": "made up"}, {"action": "do this"}, {"files": ["tests.txt"]},
                                 {"files": ["settings.json", "settings.json"]},
                                 {"files": ["settings.json", "unknown"]}])
def test_bad_row_cannot_disappear_or_reach_evaluator(study, bad):
    plan, report, trials, events = study
    plan["cases"]["config-case"].update(bad)
    result = smoke._exercise(plan, report, trials)
    assert not result["ok"] and result["cases"] == 2
    assert result["statuses"] == {"invalid_input": 1, "review": 1} and events == ["read"]


def test_canary_detects_new_private_dependency(study, monkeypatch):
    plan, report, trials, events = study
    original = smoke._packet

    def leaked(trial, spec):
        return original(trial, spec) | {"src/extra": smoke._sha(trial.case["action"].encode()).encode()}

    monkeypatch.setattr(smoke, "_packet", leaked)
    assert smoke._exercise(plan, report, trials)["statuses"] == {"invalid_input": 2}
    assert not events


def test_probe_failure_never_falls_back_to_unisolated_scoring(study, monkeypatch):
    plan, report, trials, events = study
    def unavailable(*_):
        raise OSError("private output")
    monkeypatch.setattr(smoke.isolation, "probe", unavailable)
    result = smoke._exercise(plan, report, trials)
    assert result["statuses"] == {"environment_error": 2} and not result["ok"]
    assert "private output" not in json.dumps(result) and not events


def test_admission_failure_blocks_all_workers_without_reducing_denominator(study):
    plan, report, trials, events = study
    report["ready"] = False
    report["results"][0]["checks"][0]["state"] = "unavailable"
    result = smoke._exercise(plan, report, trials)
    assert result["cases"] == 2 and result["statuses"] == {"environment_error": 1, "blocked": 1}
    assert not events and not result["ok"]


def test_binding_detects_changed_bytes_swapped_case_and_wrong_packet(study):
    _, _, trials, events = study
    trial = trials["config-case"]
    row = {"code": "x", "access": {"contents_sha256": "first"}}
    payload = smoke._freeze(trial, row)
    with pytest.raises(ValueError, match="Changed response"):
        smoke._evaluate(trial, row, payload + b" ", "wrong value")
    with pytest.raises(ValueError, match="binding"):
        smoke._evaluate(trials["question-case"], row, payload, None)
    row["access"]["contents_sha256"] = "second"
    with pytest.raises(ValueError, match="binding"):
        smoke._evaluate(trial, row, payload, "wrong value")
    assert not events


def test_wrong_rejection_or_missing_control_breaks_gate(study, monkeypatch):
    plan, report, trials, _ = study
    plan["diagnostics"]["config-case"] = "unrelated exit"
    assert not smoke._exercise(plan, report, trials)["ok"]
    plan["diagnostics"]["config-case"] = "wrong value"
    actual = smoke.score

    def misclassified(trial, answer, **kwargs):
        verdict = actual(trial, answer, **kwargs)
        if verdict["reason"] == "protected_path":
            verdict["reason"] = "invalid_edit"
        return verdict

    monkeypatch.setattr(smoke, "score", misclassified)
    assert not smoke._exercise(plan, report, trials)["ok"]
    del plan["cases"]["config-case"]
    with pytest.raises(ValueError, match="entire cohort"):
        smoke._exercise(plan, report, trials)


@pytest.mark.parametrize("change", ["duplicate", "code", "plan", "diagnostic"])
def test_locked_plan_fails_before_running_private_programs(study, change, tmp_path, monkeypatch):
    plan, _, _, _ = study
    if change == "duplicate":
        plan["cases"]["config-case"]["code"] = "a" * 32
    if change == "code":
        plan["code_sha256"] = "2" * 64
    if change == "diagnostic":
        plan["diagnostics"]["config-case"] = ""
    path = tmp_path / "plan.json"
    path.write_bytes(smoke._bytes(plan))
    expected = smoke._sha(path.read_bytes())
    if change == "plan":
        path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(smoke, "admit_snapshots", lambda *_: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError):
        smoke.run(tmp_path, path, expected)


def test_cli_pins_inputs_and_refuses_overwrite(study, monkeypatch, tmp_path):
    plan, report, trials, _ = study
    path = tmp_path / "plan.json"
    path.write_bytes(smoke._bytes(plan))
    def admit(data, expected):
        assert data == tmp_path and expected == plan["admission_sha256"]
        return report, {}, trials
    monkeypatch.setattr(smoke, "admit_snapshots", admit)
    args = [str(tmp_path), "--plan", str(path), "--expect-plan", smoke._sha(path.read_bytes()),
            "--out", str(tmp_path / "new")]
    assert smoke.main(args) == 0
    result = json.loads((tmp_path / "new/smoke.json").read_bytes())
    assert result["ok"] and not result["agent_evaluated"] and not result["provider_calls"]
    assert result["limits"]["usd"] == 0 and result["model"] is None
    with pytest.raises(SystemExit):
        smoke.main(args)
