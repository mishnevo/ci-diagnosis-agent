"""Apply a candidate to a disposable snapshot and check it with an operator-owned contract."""
import csv
import fnmatch
import io
import os
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from .observations import read_json
from .open_sources import clean, relative


class Contract:
    def __init__(self, path):
        spec = read_json(path)
        self.editable = spec["editable"]
        self.protected = spec.get("protected", [])
        self.checks = spec["checks"]
        self.target = spec["target"]
        for patterns in (self.editable, self.protected):
            if not isinstance(patterns, list) or any(not isinstance(p, str) or not relative(p) for p in patterns):
                raise ValueError("Expected a list of path patterns")
        if not self.editable or not isinstance(self.checks, list) or not 1 <= len(self.checks) <= 24:
            raise ValueError("Supply editable paths and 1–24 independent checks")
        for c in self.checks:
            if (not isinstance(c, dict) or not isinstance(c.get("name"), str) or not c["name"]
                    or not isinstance(c.get("argv"), list) or not c["argv"]
                    or not all(isinstance(a, str) and a and "\0" not in a for a in c["argv"])
                    or not isinstance(c.get("success"), str) or not c["success"]
                    or not isinstance(c.get("failure", ""), str)):
                raise ValueError("Each check needs a name, argv and a positive success marker")
        names = [c["name"] for c in self.checks]
        if len(names) != len(set(names)) or self.target not in names:
            raise ValueError("Select a unique target check")

    def permits(self, path):
        return (any(fnmatch.fnmatchcase(path, p) for p in self.editable)
                and not any(fnmatch.fnmatchcase(path, p) for p in self.protected))


def apply_patch(directory, patch, contract, revision):
    if not isinstance(patch, str) or not 1 <= len(patch.encode()) <= 48000 or "\0" in patch:
        raise ValueError("Expected a bounded unified text diff")
    if re.search(r"^(?:new file mode|deleted file mode|(?:new|old) mode|rename |copy |similarity index|GIT binary patch|Binary files |[+-]{3} /dev/null)", patch, re.M):
        raise ValueError("Only edits to existing regular text files are allowed")
    raw = (patch.rstrip("\n") + "\n").encode()

    def apply(*args):
        r = subprocess.run(["git", "apply", "--no-index", *args, "-"], cwd=directory,
                           input=raw, capture_output=True, timeout=10)
        if r.returncode:
            raise ValueError("Invalid unified diff or its context does not match the incident commit")
        return r.stdout

    paths = []
    for row in apply("--numstat", "-z").split(b"\0"):
        if row:
            added, removed, name = row.split(b"\t", 2)
            path = relative(name.decode())
            if not added.isdigit() or not removed.isdigit() or path not in revision.entries or not contract.permits(path):
                raise ValueError("The patch changes a binary, missing or protected path")
            paths.append(path)
    if not paths or len(paths) > 12:
        raise ValueError("Expected changes to 1–12 permitted files")
    apply("--check")
    apply()
    if all((directory / p).read_bytes() == revision.file(p) for p in paths):
        raise ValueError("Patch makes no change")
    return paths


MARKER = b"CI_AGENT_CHECK_STARTED\n"


def mount_arg(source, target, readonly=False):
    row = io.StringIO()
    fields = ["type=bind", "source=" + str(source), "target=" + str(target)]
    csv.writer(row).writerow(fields + (["readonly"] if readonly else []))
    return row.getvalue().strip()


def sandbox(directory, argv, image, frozen):
    # The verifier owns the command and executable. The model supplies only a patch.
    shell = ["/bin/sh", "-c", 'printf "CI_AGENT_CHECK_STARTED\\n"; exec "$@"', "check", *argv]
    if image:
        if image.startswith("-") or not shutil.which("docker"):
            raise ValueError("A local Docker image and the docker client are required")
        name = "ci-check-" + uuid.uuid4().hex
        cmd = ["docker", "run", "--rm", "--pull=never", "--name", name, "--network=none", "--read-only",
               "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=128", "--cpus=2",
               "--memory=768m", "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m", "--user", f"{os.getuid()}:{os.getgid()}",
               "--mount", mount_arg(directory, "/work"), "--workdir=/work", "--env=HOME=/tmp", "--env=LANG=C.UTF-8"]
        for source, dest in frozen:
            cmd.extend(["--mount", mount_arg(source, dest, readonly=True)])
        return [*cmd, "--entrypoint=/bin/sh", image, *shell[1:]], name
    if not all(shutil.which(tool) for tool in ("unshare", "bwrap")):
        raise ValueError("Verification needs Linux user namespaces + bubblewrap, or --image for Docker")
    cmd = ["unshare", "--user", "--map-root-user", "--net", "bwrap", "--die-with-parent", "--new-session",
           "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
           "--setenv", "PATH", "/usr/bin:/bin:/usr/local/bin", "--setenv", "LANG", "C.UTF-8",
           "--setenv", "HOME", "/tmp"]
    for path in [Path("/bin"), Path("/lib"), Path("/lib64"), Path("/etc/alternatives"), *Path("/etc").glob("java-*-openjdk")]:
        if path.is_symlink():
            cmd.extend(["--symlink", os.readlink(path), str(path)])
        elif path.is_dir():
            cmd.extend(["--ro-bind", str(path), str(path)])
    cmd.extend(["--bind", str(directory), "/work"])
    for source, dest in frozen:
        cmd.extend(["--ro-bind", str(source), str(dest)])
    return [*cmd, "--chdir", "/work", *shell], None


def run_check(directory, check, timeout, image=None, frozen=()):
    if timeout <= 0:
        return {"name": check["name"], "state": "unavailable", "detail": "time budget exhausted"}
    try:
        cmd, container = sandbox(directory, check["argv"], image, frozen)
    except ValueError as e:
        return {"name": check["name"], "state": "unavailable", "detail": str(e)}
    captured = bytearray()
    deadline = time.monotonic() + timeout
    failure = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True) as proc:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        failure = "check timed out"
                        break
                    data = os.read(proc.stdout.fileno(), 16384)
                    if not data:
                        break
                    captured.extend(data)
                    if len(captured) > 1024 * 1024:
                        failure = "check output exceeded 1 MiB"
                        break
                if not failure:
                    proc.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                failure = "check timed out"
            finally:
                if failure:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    if container:
                        subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=10)
    if MARKER not in captured:
        failure = failure or clean(captured.decode(errors="replace")[-600:]) or "sandbox did not start"
    output = clean(captured.partition(MARKER)[2].decode(errors="replace"))
    if failure or proc.returncode in {125, 126, 127}:
        state = "unavailable"
    elif proc.returncode == 0 and check["success"] in output:
        state = "passed"
    elif proc.returncode != 0:
        state = "failed"
    else:
        state = "missing_success_marker"
    return {"name": check["name"], "state": state, "exit": proc.returncode, "detail": failure,
            "output": output[-3500:], "_full_output": output, "matches_failure": check.get("failure", "") in output}


class Verifier:
    def __init__(self, revision, contract, baseline, image=None):
        self.revision, self.contract, self.baseline, self.image = revision, contract, baseline, image
        if image:
            if image.startswith("-") or not shutil.which("docker"):
                raise ValueError("--image requires Docker and a local image name")
            lookup = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                                    capture_output=True, text=True, timeout=15)
            if lookup.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", lookup.stdout.strip()):
                raise ValueError("The verification image is unavailable locally")
            self.image = lookup.stdout.strip()
        revision.snapshot(baseline)
        protected = {Path(p) for p in revision.entries if any(fnmatch.fnmatchcase(p, x) for x in contract.protected)}
        mixed = {parent for p in revision.entries if Path(p) not in protected for parent in Path(p).parents}
        roots = set()
        for path in protected:
            root = path
            for parent in path.parents:
                if parent == Path(".") or parent in mixed:
                    break
                root = parent
            roots.add(root)
        self.frozen = [(baseline / p, Path("/work") / p) for p in sorted(roots)]

    def run(self, patch, budget):
        with tempfile.TemporaryDirectory(prefix="ci-open-check-") as tmp:
            root = Path(tmp)
            candidate = root / "candidate"
            shutil.copytree(self.baseline, candidate)
            changed = apply_patch(candidate, patch, self.contract, self.revision) if patch is not None else []
            checks = []
            for i, check in enumerate(self.contract.checks):
                # Every check starts with the same clean inputs, including after a destructive build.
                workspace = root / f"check-{i}"
                shutil.copytree(candidate, workspace)
                checks.append(run_check(workspace, check, min(120, budget.remaining()), self.image, self.frozen))
                if checks[-1]["state"] == "unavailable":
                    break
            return {"changed": changed, "checks": checks,
                    "passed": len(checks) == len(self.contract.checks) and all(c["state"] == "passed" for c in checks)}
