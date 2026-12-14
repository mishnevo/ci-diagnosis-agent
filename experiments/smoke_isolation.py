"""Offline access probe. The worker is fixed; never execute files in the packet."""
import hashlib
import json
import secrets
import subprocess
import tempfile
import time
from pathlib import Path

from ci_agent.open_sources import MAX_BLOB, relative

_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
_PYTHON = "/usr/bin/python3"
TIMEOUT = 10
MAX_FILES = 257  # request.json + at most 256 admitted files
MAX_BYTES = MAX_BLOB  # 8 MiB across the entire packet

# No repo/import path, files, answers, commands or secret strings interpolated here.
_WORKER = r"""
import errno, hashlib, json, os, socket, sys
from pathlib import Path

def check(ok):
    if not ok:
        sys.exit(1)

check(os.getcwd() == "/work" and not os.listdir("/tmp"))
check(set(os.environ) <= {"LANG", "PWD"} and os.getenv("PWD", "/work") == "/work")
for path in ("../private/answer", "../.git/HEAD", ".git", "/proc", "/sys", "/usr/bin/git"):
    check(not os.path.lexists(path))

try:
    with open("request.json", "ab"):
        sys.exit(1)
except OSError as exc:
    check(exc.errno == errno.EROFS)

# UDP connect checks local routing without sending packets, even if isolation broke.
try:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect(("127.0.0.1", 9))
        sys.exit(1)
except OSError as exc:
    check(exc.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EACCES, errno.EPERM))

request = Path("request.json").read_bytes()
prompt = json.loads(request)
check(set(prompt) == {"id", "instruction", "requirement", "failure", "source_modes"})
allowed = {"src/" + path for path in prompt["source_modes"]}
check(set(prompt["source_modes"].values()) <= {"0644", "0755"})
for path in Path(".").rglob("*"):
    check(not path.is_symlink())
    if not path.is_dir():
        check(path.is_file() and (str(path) in allowed or str(path) == "request.json"))

def read_source(name):
    if name not in allowed:
        return None
    return Path(name).read_bytes()

for denied in ("src/../request.json", "/private/answer", "src/.git/HEAD", "../.git/HEAD"):
    check(read_source(denied) is None)
inventory = {"request.json": hashlib.sha256(request).hexdigest()}
for name in sorted(allowed):
    inventory[name] = hashlib.sha256(read_source(name)).hexdigest()
print(hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest())
"""


def _command():
    # Resolve dependencies of the trusted system interpreter only, never input files.
    deps = subprocess.run(["/usr/bin/ldd", _PYTHON], env=_ENV, stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=TIMEOUT, check=True).stdout.decode()
    stdlib = "/usr/lib/" + Path(_PYTHON).resolve().name
    command = ["/usr/bin/unshare", "--user", "--map-root-user", "--net",
               "/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-pid",
               "--unshare-ipc", "--unshare-uts", "--hostname", "offline", "--cap-drop", "ALL",
               "--clearenv", "--setenv", "LANG", "C.UTF-8", "--tmpfs", "/tmp"]
    for path in [_PYTHON, stdlib, *(s for s in deps.split() if s.startswith("/"))]:
        command.extend(["--ro-bind", path, path])
    return command + ["--ro-bind", ".", "/work", "--chdir", "/work", "--remount-ro", "/",
                      "--", _PYTHON, "-I", "-B", "-S", "-c", _WORKER]


def probe(files, canaries=()):
    """Confirm exact visibility of a public byte snapshot; no unsandboxed fallback."""
    markers = tuple(c.encode() for c in canaries)
    decoy = secrets.token_hex(24).encode()
    forbidden = (*markers, decoy)

    def scan(value):
        if any(m in value for m in forbidden):
            raise ValueError("Private marker in public channel")

    if not isinstance(files, dict) or "request.json" not in files or len(files) > MAX_FILES:
        raise ValueError("Expected one bounded packet")
    inventory = {}
    size = 0
    for name, data in files.items():
        relative(name)
        if ((name != "request.json" and not name.startswith("src/"))
                or ".git" in name.casefold().split("/") or not isinstance(data, bytes)):
            raise ValueError("Invalid public file")
        size += len(data)
        if size > MAX_BYTES:
            raise ValueError("Public packet too large")
        scan(name.encode())
        scan(data)
        inventory[name] = hashlib.sha256(data).hexdigest()
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for marker in (root / "private/answer", root / ".git/HEAD"):
            marker.parent.mkdir()
            marker.write_bytes(decoy)
        public = root / "public"
        for name, data in files.items():
            dest = public / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        try:
            deadline = time.monotonic() + TIMEOUT
            command = _command()
            for arg in command:
                scan(arg.encode())
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise OSError("Startup timeout")
            result = subprocess.run(command, cwd=public, env=_ENV, stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=remaining, start_new_session=True)
        except (OSError, subprocess.SubprocessError):
            raise OSError("Isolated worker unavailable") from None
    scan(result.stdout)
    scan(result.stderr)
    if result.returncode or result.stderr or result.stdout != (digest + "\n").encode():
        raise OSError("Isolation or packet receipt check failed")
    return {"files": len(files), "bytes": size, "contents_sha256": digest,
            "read_only": True, "private_unreachable": True, "network_isolated": True,
            "canaries": len(markers)}
