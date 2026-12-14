"""Private-series controller: synthetic data only. HTTP never leaves this process."""
import io
import json
import urllib.request
from types import SimpleNamespace

import pytest

from experiments import holdout as h


def manifest():
    ids = [f"{i:032x}" for i in range(30)]
    cases = {str(i): {"code": v} for i, v in enumerate(ids)}
    common = dict(admission_sha256="b" * 64, code_sha256="c" * 64)
    plan = dict(common, cases=cases, version=1)
    receipt = dict(common, plan_sha256="d" * 64, matched=30, ok=True, agent_evaluated=False,
                   results=[{"matched": True, "code": v} for v in ids])
    design = dict(modes=list(h.modes.MODES), attempts_planned=450, repeats=3, plan_sha256="d" * 64,
                  blocks=[dict(case=v, repeat=r, order=list(h.modes.MODES)) for v in ids for r in (1, 2, 3)])
    spec = {"files": {"smoke_plan.json": "d" * 64}}
    return plan, receipt, design, spec


def test_import_order_not_permission_or_provider():
    plan, receipt, design, spec = manifest()
    design.update(provider="other", authorized_usd=999)
    rows = h.schedule(plan, receipt, design, spec)
    assert len(rows) == 450 and len({tuple(row.values()) for row in rows}) == 450
    assert all(row.keys() == {"code", "repeat", "mode"} for row in rows)
    assert [r["mode"] for r in rows[:5]] == list(h.modes.MODES)


@pytest.mark.parametrize("change", ["ids", "flag", "lock", "duplicate", "repeat", "modes", "missing", "agent"])
def test_schedule_rejects_bad_or_incomplete_blocks(change):
    plan, receipt, design, spec = manifest()
    blocks = design["blocks"]
    if change == "ids":
        plan["cases"]["0"] = plan["cases"]["1"]
    elif change == "flag":
        receipt["results"][0]["matched"] = 1
    elif change == "lock":
        receipt["admission_sha256"] = "0" * 64
    elif change == "duplicate":
        blocks[0] = blocks[1]
    elif change == "repeat":
        blocks[0]["repeat"] = True
    elif change == "modes":
        blocks[0]["order"][0] = "C"
    elif change == "missing":
        blocks.pop()
    else:
        receipt["agent_evaluated"] = True
    with pytest.raises(ValueError):
        h.schedule(plan, receipt, design, spec)


@pytest.mark.parametrize("corrupt", ["start", "prompt", "phase", "extra"])
def test_no_provider_request_when_prompt_changed(corrupt):
    class Spy:
        model = "test"

        def complete(self, *args):
            pytest.fail("unexpected model request")

    bridge = h.Boundary(Spy(), h._hash({}), "B")
    packet = {"phase": "oneshot", "start": {}}
    prompt = h.modes.PROMPTS["oneshot"]
    if corrupt == "start":
        packet["start"]["id"] = "other"
    elif corrupt == "prompt":
        prompt += "extra"
    elif corrupt == "phase":
        packet["phase"] = "plan"
    else:
        packet["extra"] = "unrelated"
    with pytest.raises(ValueError):
        bridge.complete([{"content": prompt}, {"content": json.dumps(packet)}], 20, 1)
    assert not bridge.calls


@pytest.fixture
def series(monkeypatch):
    # Exercise the real protocol and budget code without requiring namespaces.
    # Linux subprocess boundary tests live in test_holdout_sandbox.
    request = dict(id="blind", instruction="Inspect", requirement="Compile",
                   failure="Compilation error", source_modes={"a.py": "0644"})
    sources = {"a.py": b"import missing\n"}
    start = h.modes.start_packet(request, sources)
    trial = SimpleNamespace(case=dict(diagnosis="d", action="a", scope="s", family="f", path="a.py"))
    prepared = {"blind": (trial, {"code": "blind", "files": ["a.py"]}, {}, h._hash(start), "digest")}
    rows = [dict(code="blind", repeat=1, mode=m) for m in h.modes.MODES]

    def execute(packet, mode, bridge, limits, markers):
        budget = h.box.Budget(**limits)

        class HostError(Exception):
            """A host failure is never sent over the pipe to the worker."""

        class Pipe:
            def complete(self, messages, maximum, timeout):
                frame = {"messages": messages, "max_output": maximum, "timeout": timeout}
                try:
                    raw = h.box._complete(frame, bridge, budget, float("inf"), lambda data: None)
                except (h.box.BudgetStop, h.box.ProviderError) as error:
                    raise HostError from error
                response = json.loads(raw)
                return response["reply"], response["used"]

        try:
            return h.modes.run_mode(mode, request, sources, Pipe(), limits)
        except HostError as error:
            raise error.__cause__

    monkeypatch.setattr(h.box, "execute", execute)
    monkeypatch.setattr(h, "score", lambda *a, **k: {"status": "rejected"})
    return rows, prepared


@pytest.mark.parametrize("tamper", ["time", "missing", "summary", "manifest", "environment", "prompt"])
def test_offline_gate_checks_full_records_and_normalized_series(tmp_path, series, tamper):
    rows, prepared = series
    spec, env = {"foo": "bar"}, {"os": 1}
    lock = h._hash(spec)
    h._write(tmp_path / "manifest.json", dict(protocol=spec, provider="scripted", max_usd="0",
                                             order=rows, environment=env, lock_sha256=lock))
    summary = h.collect(tmp_path, rows, prepared, None, lock)
    assert summary["ok"] and summary["provider_calls"] == 0 and summary["scripted_calls"] == 9
    h._gate(tmp_path, lock, rows, prepared, env)
    if tamper == "missing":
        (tmp_path / "frozen.json").unlink()
    elif tamper == "environment":
        env["os"] = 2
    else:
        target = {"summary": "summary.json", "manifest": "manifest.json"}.get(tamper, "attempts/0000.json")
        path = tmp_path / target
        data = h.metadata(path)
        if tamper == "time":
            data["result"]["usage"]["elapsed_seconds"] = 9999
        elif tamper == "summary":
            data["series_sha256"] = "changed"
        elif tamper == "manifest":
            data["protocol"]["foo"] = "changed"
        else:
            data["calls"][0]["request_sha256"] = "changed"
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        h._gate(tmp_path, lock, rows, prepared, env)


@pytest.mark.parametrize("scenario", ["malformed", "outage", "no_usage", "low_budget", "bad_schema"])
def test_paid_path_with_mocked_http_preserves_denominators(monkeypatch, tmp_path, series, scenario):
    rows, prepared = series
    wire = []

    def respond(self, request, timeout):
        wire.append(request)
        if scenario == "outage":
            raise TimeoutError
        usage = dict(prompt_tokens=100, completion_tokens=20, total_tokens=120,
                     prompt_cache_hit_tokens=10, prompt_cache_miss_tokens=90)
        if scenario == "no_usage":
            usage = {}
        content = '{"reason":"no evidence"}'
        if len(wire) == 1:
            content = '{"kind":"garbage"}' if scenario == "bad_schema" else 'invalid JSON'
        reply = dict(model=h.short_pilot.MODEL, usage=usage, choices=[dict(message={"content": content})])
        return io.BytesIO(json.dumps(reply).encode())

    def score_after_freeze(*args, **kwargs):
        assert len(wire) == len(rows) == len(h.metadata(tmp_path / "frozen.json")["attempts_sha256"])
        return {"status": "rejected"}

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", respond)
    monkeypatch.setattr(h, "score", score_after_freeze)
    live = h.short_pilot.PilotTransport("dummy-provider-secret", ".000001" if scenario == "low_budget" else ".20")
    summary = h.collect(tmp_path, rows, prepared, live, "lock")
    assert summary["attempts"] == len(rows) and summary["provider_calls"] == len(wire)
    assert len(json.loads((tmp_path / "verdicts.json").read_text())) == len(rows)
    assert all("dummy-provider-secret" not in p.read_text() for p in tmp_path.rglob("*.json"))
    if scenario in ("malformed", "bad_schema"):
        assert summary["ok"] and summary["statuses"] == {"invalid_response": 1, "abstained": 4}
        assert summary["tokens"] == 600 and summary["estimated_high_usd"] == pytest.approx(5 * .00005106)
        first = h.metadata(tmp_path / "attempts/0000.json")["calls"][0]
        if scenario == "malformed":
            assert first["invalid_completion"] is True and "reply_sha256" not in first
        else:
            assert "reply_sha256" in first
    elif scenario == "low_budget":
        assert not wire and not summary["ok"] and summary["estimated_high_usd"] == 0
        assert summary["statuses"] == {"budget_exhausted": 1, "not_started": 4}
    else:
        assert len(wire) == 1 and not summary["ok"] and summary["estimated_high_usd"] is None
        assert summary["stop_reason"] and summary["statuses"] == {"provider_error": 1, "not_started": 4}


def test_blinded_action_review_not_diagnosis_grade(series, monkeypatch):
    _, prepared = series
    proposal = {"location": "a.py", "question": "X or Y?"}
    record = dict(mode="D", result=dict(status="proposed", proposal=proposal, trace=["private"]))
    monkeypatch.setattr(h, "score", lambda *a, **k: {"status": "review", "decision_sha256": "digest"})
    review = {}
    verdict = h._assess(record, prepared["blind"], review)
    assert review == {"digest": {"code": "blind", "proposal": proposal}}
    assert verdict["file"] == "match" and verdict["status"] == "review"


def test_h2_comparison_requires_two_equal_nonempty_plan_histories():
    audit = h._pair_plans({("a", 1): {"D": None, "D-fixed": None},
                           ("a", 2): {"D": "a", "D-fixed": "b"},
                           ("b", 1): {"D": "a", "D-fixed": "a"}})
    assert [row["status"] for row in audit] == ["missing", "different", "identical"]


@pytest.mark.parametrize("missing", ["gate", "key", "cost", "lock"])
def test_cli_refuses_incomplete_launch_before_admission(monkeypatch, tmp_path, missing):
    plan, receipt, design, spec = manifest()
    monkeypatch.setattr(h, "protocol", lambda _: (spec, [plan, receipt, receipt, design]))
    monkeypatch.setattr(h, "_prepare", lambda *a: pytest.fail("passed launch guard"))
    monkeypatch.setenv("CI_AGENT_API_KEY", "" if missing == "key" else "dummy")
    args = ["--provider", h.short_pilot.MODEL, "--kit", "test", "--data", "data", "--out", str(tmp_path / "out")]
    if missing != "gate":
        args += ["--gate", "out"]
    if missing != "cost":
        args += ["--max-usd", "1"]
    if missing != "lock":
        args += ["--expect-lock", h._hash(spec)]
    with pytest.raises(SystemExit) as exc:
        h.main(args)
    assert exc.value.code == 2 and not (tmp_path / "out").exists()
