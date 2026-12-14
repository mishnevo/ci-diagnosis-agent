"""One isolated strategy per packet. Only the trusted host may call a provider."""
import hashlib
import json
import math
import os
import re
import secrets
import select
import subprocess
import tempfile
import time
from pathlib import Path

from ci_agent.investigation import Budget
from ci_agent.open_sources import relative
from . import smoke_isolation as isolation

_ROOT = Path(__file__).resolve().parents[1]
# open_plan -> open_sources -> actions_transfer -> transfer -> examples.transfer.pipeline.
# Copy files individually: no checkout, evaluator, credentials, answers or replay scripts.
_MODULES = (
    "experiments/holdout_modes.py", "ci_agent/__init__.py", "ci_agent/investigation.py",
    "ci_agent/selection.py", "ci_agent/open_plan.py", "ci_agent/graph_investigation.py",
    "ci_agent/open_sources.py", "ci_agent/actions_transfer.py", "ci_agent/transfer.py",
    "ci_agent/observations.py", "examples/transfer/pipeline.py",
)
_PRIVATE = {".git", "solution", "control", "case.json", "hidden.py", "check.py", "hosted.json", "passed.log"}
_MAX_FRAME = 1024 * 1024
_MAX_REPLY = 131072

# Run the T13.2 access checks *inside this same process*. No model call is
# possible before the host verifies its content receipt and replies with limits.
_RUN = r"""
sys.stdout.flush()
check("/work" not in sys.path and "" not in sys.path)
sys.path.insert(0, "/runtime")
from experiments.holdout_modes import run_mode

def send(obj):
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)

config = json.loads(sys.stdin.readline())
class Bridge:
    model = config["model"]

    def complete(self, messages, max_output, timeout):
        send({"messages": messages, "max_output": max_output, "timeout": timeout})
        response = json.loads(sys.stdin.readline())
        return response["reply"], response["used"]

sources = {name[4:]: read_source(name) for name in sorted(allowed)}
check(all(hashlib.sha256(data).hexdigest() == inventory["src/" + path] for path, data in sources.items()))
send({"result": run_mode(config["mode"], prompt, sources, Bridge(), config["limits"])})
"""


class BudgetStop(ValueError):
    """The host refused to reserve another request."""


class ProviderError(OSError):
    """A provider call failed. Do not retry it implicitly or return its error text."""


def _check(ok):
    if not ok:
        raise ValueError("Invalid isolated strategy protocol")


def _encode(obj):
    try:
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Invalid JSON frame") from None


def _decode(data):
    def unique(pairs):
        value = dict(pairs)
        _check(len(value) == len(pairs))
        return value

    try:
        value = json.loads(data.decode(), object_pairs_hook=unique)
        _check(isinstance(value, dict))
        return value
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON frame") from None


def _prepare(root, packet, scan):
    _check(isinstance(packet, dict) and "request.json" in packet and 1 < len(packet) <= isolation.MAX_FILES)
    digest, size = {}, 0
    for name, data in packet.items():
        relative(name)
        _check(name == "request.json" or name.startswith("src/"))
        _check(not _PRIVATE.intersection(name.casefold().split("/")) and isinstance(data, bytes))
        size += len(data)
        _check(size <= isolation.MAX_BYTES)
        scan(name.encode())
        scan(data)
        digest[name] = hashlib.sha256(data).hexdigest()
    request = _decode(packet["request.json"])
    scan(_encode(request))
    _check(set(request) == {"id", "instruction", "failure", "requirement", "source_modes"})
    _check(all(isinstance(request[k], str) for k in ("id", "instruction", "failure", "requirement")))
    _check(isinstance(request["source_modes"], dict) and
           {name[4:] for name in packet if name.startswith("src/")} == request["source_modes"].keys())
    for name, data in packet.items():
        dest = root / "public" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    for name in _MODULES:
        path = _ROOT / name
        _check(path.resolve() == path and path.is_file())
        dest = root / "runtime" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    # Detect accidental access to the parent or an attached future checkout.
    for name in ("private/answer", ".git/HEAD"):
        dest = root / name
        dest.parent.mkdir()
        dest.write_text(secrets.token_hex(24))
    return hashlib.sha256(json.dumps(digest, sort_keys=True).encode()).hexdigest().encode()


def _command():
    command = isolation._command()
    _check(command[-1] == isolation._WORKER)
    index = command.index("--remount-ro")
    command[index:index] = ["--ro-bind", "../runtime", "/runtime"]
    command[-1] += _RUN
    return command


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Isolated strategy timeout")
    return left


def _read(stream, deadline):
    # A worker sending a partial line must not defeat the wall clock or size limit.
    data = bytearray()
    while True:
        if not select.select([stream], [], [], _remaining(deadline))[0]:
            raise TimeoutError("Isolated strategy timeout")
        chunk = os.read(stream.fileno(), 65536)
        if not chunk:
            raise OSError("Isolated strategy unavailable")
        data.extend(chunk)
        _check(len(data) <= _MAX_FRAME)
        if b"\n" in chunk:
            _check(chunk.endswith(b"\n") and chunk.count(b"\n") == 1)
            return bytes(data[:-1])


def _write(stream, data, deadline):
    _check(len(data) <= _MAX_REPLY)
    view = memoryview(data + b"\n")
    while view:
        if not select.select([], [stream], [], _remaining(deadline))[1]:
            raise TimeoutError("Isolated strategy timeout")
        view = view[os.write(stream.fileno(), view):]


def _complete(call, transport, budget, deadline, scan):
    _check(set(call) == {"messages", "max_output", "timeout"})
    messages, maximum, timeout = call["messages"], call["max_output"], call["timeout"]
    _check(isinstance(messages, list) and len(messages) == 2)
    for message, role in zip(messages, ("system", "user")):
        _check(isinstance(message, dict) and set(message) == {"role", "content"} and message["role"] == role)
        _check(isinstance(message["content"], str) and message["content"].strip())
        scan(message["content"].encode())
    # The user payload is itself a JSON object; scan decoded Unicode escapes.
    scan(_encode(_decode(messages[1]["content"].encode())))
    _check(type(timeout) in (float, int) and 0 < timeout <= 30)
    _check(type(maximum) is int and 1 <= maximum <= 2048)
    bound = 64 + sum(len(m["content"].encode()) for m in messages)
    _check(bound <= 48000)
    if budget.model_calls >= budget.max_model_calls or budget.charged_tokens + bound + maximum > budget.max_tokens:
        raise BudgetStop("Attempt budget exhausted")
    _remaining(deadline)
    try:
        preflight = getattr(transport, "preflight", None)
        if preflight is not None and not preflight(bound, maximum):
            raise BudgetStop("Series budget exhausted")
        budget.model_calls += 1
        reply, used = transport.complete(messages, maximum, min(timeout, _remaining(deadline)))
    except BudgetStop:
        raise
    except Exception:
        raise ProviderError("Provider failed") from None
    _check(isinstance(reply, dict) and (used is None or type(used) is int and used > 0))
    budget.charged_tokens += used or bound + maximum
    if budget.charged_tokens > budget.max_tokens:
        raise BudgetStop("Reported usage exceeded attempt budget")
    response = _encode({"reply": reply, "used": used})
    scan(response)
    return response


def _exchange(proc, config, digest, transport, budget, deadline, scan):
    os.set_blocking(proc.stdin.fileno(), False)
    _check(_read(proc.stdout, deadline) == digest)
    _write(proc.stdin, config, deadline)
    while True:
        frame = _decode(_read(proc.stdout, deadline))
        scan(_encode(frame))
        if set(frame) == {"result"}:
            break
        _write(proc.stdin, _complete(frame, transport, budget, deadline, scan), deadline)
    proc.stdin.close()
    if proc.wait(timeout=_remaining(deadline)) or proc.stdout.read(1):
        raise OSError("Unexpected strategy output")
    result = frame["result"]
    _check(isinstance(result, dict) and isinstance(result.get("status"), str))
    usage = result.get("usage")
    _check(isinstance(usage, dict) and type(usage.get("model_calls")) is int
           and usage["model_calls"] == budget.model_calls and type(usage.get("charged_tokens")) is int
           and usage["charged_tokens"] == budget.charged_tokens)
    return result


def execute(packet, mode, transport, limits, canaries=()):
    """No fallback. The host transport must honor the per-request timeout it receives."""
    _check(mode in ("B", "C", "D", "D-fixed", "D-no-memory"))
    _check(isinstance(limits, dict) and all(type(v) in (int, float) and math.isfinite(v) for v in limits.values()))
    budget = Budget(**limits)
    _check(0 < budget.seconds <= 3600)
    if mode == "B":
        budget.max_model_calls = min(1, budget.max_model_calls)
    _check(isinstance(transport.model, str) and re.fullmatch(r"[a-zA-Z0-9._/-]{1,120}", transport.model))
    # Active host credentials must neither reach the strategy nor be echoed back.
    credentials = [os.getenv(key) for key in ("CI_AGENT_API_KEY", "DEEPSEEK_API_KEY", "GH_TOKEN", "GITHUB_TOKEN")]
    credentials.append(getattr(transport, "api_key", None))
    markers = tuple(value.encode() for value in (*canaries, *credentials) if value)

    def scan(data):
        _check(not any(marker in data for marker in markers))

    config = _encode({"mode": mode, "model": transport.model, "limits": limits})
    scan(config)
    deadline = time.monotonic() + budget.seconds
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        digest = _prepare(root, packet, scan)
        cmd = _command()
        for arg in cmd:
            scan(arg.encode())
        with subprocess.Popen(cmd, cwd=root / "public", env=isolation._ENV, start_new_session=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              bufsize=0) as proc:
            try:
                return _exchange(proc, config, digest, transport, budget, deadline, scan)
            finally:
                if proc.poll() is None:
                    proc.kill()
