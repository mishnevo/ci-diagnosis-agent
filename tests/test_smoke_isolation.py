"""Synthetic public packets only. No private data or network requests."""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from experiments import smoke_isolation as isolation

REQUEST = {"id": "test", "instruction": "inspect", "requirement": "test", "failure": "failed",
           "source_modes": {"dir/a.py": "0644", "b": "0755"}}
PACKET = {"request.json": json.dumps(REQUEST).encode(), "src/dir/a.py": b"raise RuntimeError()", "src/b": b""}
CANARY = "NONPUBLIC_510524"


def namespaces():
    if not all(Path("/usr/bin", command).is_file() for command in ("unshare", "bwrap", "ldd", "python3")):
        pytest.skip("Needs system Python, ldd, unshare and bwrap")
    if subprocess.run(["/usr/bin/unshare", "-Urn", "/usr/bin/bwrap", "--version"],
                      capture_output=True).returncode:
        pytest.skip("Linux user/network namespaces not available")


def test_read_only_probe_reads_every_byte_without_executing_or_inheriting(monkeypatch):
    namespaces()
    monkeypatch.setenv("PARENT_SECRET", CANARY)
    result = isolation.probe(PACKET, (c for c in [CANARY]))
    inventory = {name: hashlib.sha256(data).hexdigest() for name, data in PACKET.items()}
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    assert result == {"files": 3, "bytes": sum(map(len, PACKET.values())), "contents_sha256": digest, "read_only": True,
                      "private_unreachable": True, "network_isolated": True, "canaries": 1}
    assert isolation.probe(dict(reversed(PACKET.items())), [CANARY]) == result


@pytest.mark.parametrize("broken", ["writable", "private", "future"])
def test_worker_detects_broken_boundary(monkeypatch, broken):
    namespaces()
    command = isolation._command()
    bind = command.index(".") - 1
    if broken == "writable":
        command[bind] = "--bind"
    else:
        folder = "private" if broken == "private" else ".git"
        command[bind:bind] = ["--ro-bind", "../" + folder, "/" + folder]
    monkeypatch.setattr(isolation, "_command", lambda: command)
    with pytest.raises(OSError, match="Isolation"):
        isolation.probe(PACKET)


@pytest.mark.parametrize("change", [{"src/../solution": b"x"}, {"/src/test": b"x"},
                                    {"src/.GiT/HEAD": b"x"}, {"src/sub/.git": b"x"},
                                    {"src/x": Path("/tmp")}, {"case.json": b"x"},
                                    {"src/" + CANARY: b"x"}, {"request.json": CANARY.encode()},
                                    {"src/nested/file": CANARY.encode()}])
def test_reject_unsafe_packet_before_start(monkeypatch, change):
    monkeypatch.setattr(isolation, "_command", lambda: pytest.fail("worker must not start"))
    with pytest.raises(ValueError) as error:
        isolation.probe(PACKET | change, [CANARY])
    assert CANARY not in str(error.value)


@pytest.mark.parametrize("key, limit", [("MAX_FILES", 2), ("MAX_BYTES", 21)])
def test_packet_limits_apply_to_whole_input(monkeypatch, key, limit):
    monkeypatch.setattr(isolation, key, limit)
    monkeypatch.setattr(isolation, "_command", lambda: pytest.fail("worker must not start"))
    with pytest.raises(ValueError):
        isolation.probe(PACKET)


@pytest.mark.parametrize("failure", ["timeout", "stdout", "stderr", "unknown_receipt", "exit"])
def test_fail_closed_without_exposing_worker_diagnostics(monkeypatch, failure):
    monkeypatch.setattr(isolation, "_command", lambda: ["probe"])

    def run(command, **kwargs):
        assert command == ["probe"] and kwargs["stdin"] == subprocess.DEVNULL
        assert CANARY not in str(kwargs["env"])
        cwd = kwargs["cwd"]
        assert (cwd.parent / "private/answer").read_bytes() == (cwd.parent / ".git/HEAD").read_bytes()
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 10, stderr=CANARY.encode())
        return subprocess.CompletedProcess(command, int(failure == "exit"),
                                           CANARY.encode() if failure == "stdout" else b"wrong",
                                           CANARY.encode() if failure == "stderr" else b"")

    monkeypatch.setattr(isolation.subprocess, "run", run)
    with pytest.raises(ValueError if failure in ("stdout", "stderr") else OSError) as error:
        isolation.probe(PACKET, [CANARY])
    assert CANARY not in str(error.value)

@pytest.mark.parametrize("extra", [{"src/unlisted": b"hidden"}, {"request.json": b"{}"}])
def test_worker_checks_the_visible_inventory_against_the_request(extra):
    namespaces()
    with pytest.raises(OSError, match="Isolation"):
        isolation.probe(PACKET | extra)
