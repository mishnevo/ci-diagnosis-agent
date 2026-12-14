"""Only synthetic packets and in-memory transports. Never contact a provider."""
import json
import subprocess
from pathlib import Path

import pytest

from experiments import holdout_sandbox as box


SECRET = "PRIVATE_mx9pd_851"
REQUEST = {"id": "blind", "failure": "failed", "requirement": "compile", "instruction": "inspect",
           "source_modes": {"ci_agent.py": "0644"}}
PACKET = {"request.json": json.dumps(REQUEST).encode(), "src/ci_agent.py": b"raise SystemExit(1)"}
LIMITS = {"seconds": 8, "max_tokens": 8192, "max_model_calls": 3}
MESSAGES = [{"role": "system", "content": "inspect"}, {"role": "user", "content": "{}"}]
CALL = {"messages": MESSAGES, "timeout": 1, "max_output": 80}

# Include the real transitive imports. Only this test-only strategy is substituted.
SCRIPT = """
import os, sys
from pathlib import Path
from ci_agent.open_plan import parse_plan
from ci_agent.graph_investigation import diagnose

def run_mode(mode, request, sources, transport, limits):
    assert set(os.environ) <= {"LANG", "PWD"}
    assert "/work" not in sys.path and "/work/src" not in sys.path
    assert not Path("/runtime/experiments/admission.py").exists()
    assert not Path("/runtime/experiments/holdout_score.py").exists()
    assert not Path("/runtime/.git").exists()
    assert set(sources) == {"ci_agent.py"} and sources["ci_agent.py"] == b"raise SystemExit(1)"
    messages = [{"role": "system", "content": "inspect"}, {"role": "user", "content": "{}"}]
    reply, used = transport.complete(messages, 80, 1)
    return {"status": "done", "proposal": reply, "usage": {"model_calls": 1, "charged_tokens": used}}
"""


class Host:
    model = "offline"

    def __init__(self):
        self.calls = []

    def preflight(self, bound, max_output):
        self.calls.append((bound, max_output))
        return True

    def complete(self, messages, max_output, timeout):
        self.calls.append((messages, max_output, timeout))
        return {"reason": "stop"}, 23


@pytest.fixture
def namespaces():
    if not all(Path("/usr/bin", tool).is_file() for tool in ("python3", "bwrap", "ldd", "unshare")):
        pytest.skip("Needs Linux namespaces, Bubblewrap and system Python")
    if subprocess.run(["/usr/bin/unshare", "-Urn", "/usr/bin/bwrap", "--version"], capture_output=True).returncode:
        pytest.skip("Namespaces not available")


@pytest.fixture
def worker(namespaces, monkeypatch, tmp_path):
    for name in box._MODULES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == "experiments/holdout_modes.py":
            path.write_text(SCRIPT)
        else:
            path.write_bytes((box._ROOT / name).read_bytes())
    monkeypatch.setattr(box, "_ROOT", tmp_path)
    return tmp_path / "experiments/holdout_modes.py"


def test_real_worker_boundary_and_host_reservation(worker, monkeypatch):
    monkeypatch.setenv("PARENT_SECRET", SECRET)
    host = Host()
    result = box.execute(PACKET, "C", host, LIMITS, [SECRET])
    assert result == {"status": "done", "proposal": {"reason": "stop"},
                      "usage": {"model_calls": 1, "charged_tokens": 23}}
    assert host.calls == [(73, 80), (MESSAGES, 80, 1)]
    assert result == box.execute(PACKET, "C", Host(), LIMITS, [SECRET])


@pytest.mark.parametrize("extra", [{"src/../file": b""}, {"src/.GIT/HEAD": b""}, {"src/check.py": b""},
                                   {"src/ci_agent.py": SECRET.encode()}, {"src/unlisted": b"target"},
                                   {"request.json": json.dumps(dict(REQUEST, action=SECRET)).encode()}])
def test_bad_public_input_never_reaches_process(extra, monkeypatch):
    monkeypatch.setattr(box, "_command", lambda: pytest.fail("launched worker"))
    with pytest.raises(ValueError) as error:
        box.execute(PACKET | extra, "D", Host(), LIMITS, [SECRET])
    assert SECRET not in str(error.value)


@pytest.mark.parametrize("change", [{"timeout": 0}, {"max_output": True}, {"timeout": 60},
                                    {"max_output": 2049}, {"messages": MESSAGES[:1]},
                                    {"messages": MESSAGES[::-1]}, {"command": "run"}])
def test_bridge_is_not_a_command_or_generic_chat_interface(change):
    host = Host()
    with pytest.raises(ValueError):
        box._complete(CALL | change, host, box.Budget(**LIMITS), float("inf"), lambda _: None)
    assert not host.calls


@pytest.mark.parametrize("change", [{"max_tokens": 152}, {"max_model_calls": 0}])
def test_host_enforces_limits_even_if_worker_does_not(worker, change):
    host = Host()
    with pytest.raises(box.BudgetStop):
        box.execute(PACKET, "C", host, LIMITS | change)
    assert not host.calls


def test_series_reservation_refusal_stops_before_transport(worker):
    host = Host()
    host.preflight = lambda *_: False
    with pytest.raises(box.BudgetStop):
        box.execute(PACKET, "C", host, LIMITS)
    assert not host.calls


def test_b_never_gets_a_second_call(worker):
    host = Host()
    worker.write_text(SCRIPT.replace("    return {", "    transport.complete(messages, 80, 1)\n    return {"))
    with pytest.raises(box.BudgetStop):
        box.execute(PACKET, "B", host, LIMITS)
    assert len(host.calls) == 2  # one reservation and one completion


@pytest.mark.parametrize("failure", ["request", "reply", "error", "output", "usage", "overflow"])
def test_worker_failures_and_private_markers_cannot_cross_boundary(worker, failure):
    host = Host()
    if failure == "request":
        worker.write_text(SCRIPT.replace("inspect", SECRET))
    elif failure == "reply":
        host.complete = lambda *_: ({"reason": SECRET}, 1)
    elif failure == "error":
        def fail(*_):
            raise OSError(SECRET)
        host.complete = fail
    elif failure == "output":
        worker.write_text(SCRIPT.replace("done", SECRET))
    elif failure == "usage":
        worker.write_text(SCRIPT.replace('"charged_tokens": used', '"charged_tokens": 0'))
    else:
        worker.write_text(SCRIPT.replace("    messages =", '    print("x" * 1100000)\n    messages ='))
    with pytest.raises((ValueError, OSError)) as error:
        box.execute(PACKET, "D", host, LIMITS, [SECRET])
    assert SECRET not in str(error.value)
    if failure in ("request", "overflow"):
        assert not host.calls


@pytest.mark.parametrize("mount", [".git", "private"])
def test_host_must_receive_verified_isolation_receipt_before_any_request(worker, monkeypatch, mount):
    command = box._command()
    where = command.index("--remount-ro")
    command[where:where] = ["--ro-bind", "../" + mount, "/" + mount]
    monkeypatch.setattr(box, "_command", lambda: command)
    host = Host()
    with pytest.raises(OSError):
        box.execute(PACKET, "D-fixed", host, LIMITS)
    assert not host.calls


def test_partial_line_cannot_block_past_timeout(worker):
    worker.write_text(SCRIPT.replace("    messages =", '    print("x", end="", flush=True)\n'
                                     '    import time; time.sleep(5)\n    messages ='))
    with pytest.raises(TimeoutError):
        box.execute(PACKET, "D-no-memory", Host(), LIMITS | {"seconds": 0.4})

@pytest.mark.parametrize("mode", ["B", "C", "D", "D-fixed", "D-no-memory"])
def test_real_modes_reach_only_the_scripted_host(mode, namespaces):
    from experiments.holdout_scripted import ScriptedTransport

    result = box.execute(PACKET, mode, ScriptedTransport(), {**LIMITS, "max_tokens": 64000})
    assert result["status"] == "abstained"
    assert result["usage"]["api_calls"] == 0
    assert result["usage"]["model_calls"] == (1 if mode == "B" else 2)
    assert result["usage"]["probes"] == (0 if mode == "B" else 1)
    assert result["usage"]["charged_tokens"] == sum(e["charged_tokens"] for e in result["events"])
    assert all(e["reported_tokens"] is None for e in result["events"])


def test_api_secret_cannot_be_passed_as_a_file_or_worker_reply(worker):
    host = Host()
    host.api_key = SECRET
    with pytest.raises(ValueError):
        box.execute(PACKET | {"src/ci_agent.py": SECRET.encode()}, "B", host, LIMITS)
    assert not host.calls
    host.complete = lambda *_: ({"reason": SECRET}, 8)
    with pytest.raises(ValueError):
        box.execute(PACKET, "B", host, LIMITS)
