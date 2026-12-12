"""Apply a candidate to a disposable snapshot and check it with an operator-owned contract."""
import csv
import fnmatch
import io
import json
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

from . import action_policy
from .check_evidence import changed_failure, collect_evidence, collect_failure, validate_evidence
from .edit_scope import UnsupportedEdit, check_constraints, check_fields, validate_fields
from .open_sources import MAX_TEXT, clean, relative


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate key in the verification contract")
    return data


def _validate_control(check, protected):
    control = check["control"]
    if (not isinstance(control, dict) or set(control) != {"path", "find", "replace", "failure", "test"}
            or any(not isinstance(v, str) or not v.strip() or len(v) > 4096 or "\0" in v for v in control.values())
            or control["find"] == control["replace"]
            or control["test"] not in check.get("junit", {}).get("tests", [])):
        raise ValueError("A control defect must identify a distinct edit, failure and required JUnit test")
    path = relative(control["path"])
    if any(fnmatch.fnmatchcase(path, p) for p in protected):
        raise ValueError("A control defect cannot modify protected inputs")


class Contract:
    def __init__(self, path):
        spec = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
        if not isinstance(spec, dict) or set(spec) - {"target", "editable", "protected", "fields", "checks", "response"}:
            raise ValueError("Invalid or unknown verification contract setting")
        self.response = spec.get("response", {})
        if "response" in spec:
            action_policy.validate_response(self.response)
        self.editable = spec["editable"]
        self.protected = spec.get("protected", [])
        self.fields = spec.get("fields", {})
        self.checks = spec["checks"]
        self.target = spec["target"]
        for patterns in (self.editable, self.protected):
            if not isinstance(patterns, list) or any(not isinstance(p, str) or not relative(p) for p in patterns):
                raise ValueError("Expected a list of path patterns")
        if not self.editable or not isinstance(self.checks, list) or not 1 <= len(self.checks) <= 24:
            raise ValueError("Supply editable paths and 1–24 independent checks")
        validate_fields(self.fields)
        if any(action_policy.is_application(self.response, p) for p in self.fields):
            raise ValueError("A file cannot be both application code and automatic configuration")
        if any(not self.permits(path) for path in self.fields):
            raise ValueError("Field restrictions must refer to editable files")
        for c in self.checks:
            if (not isinstance(c, dict) or set(c) - {"name", "argv", "success", "failure", "junit", "artifact", "control"}
                    or not isinstance(c.get("name"), str) or not c["name"]
                    or not isinstance(c.get("argv"), list) or not c["argv"]
                    or not all(isinstance(a, str) and a and "\0" not in a for a in c["argv"])
                    or not isinstance(c.get("success"), str) or not c["success"].strip()
                    or len(c["success"].splitlines()) != 1
                    or not isinstance(c.get("failure", ""), str)):
                raise ValueError("Each check needs a name, argv and a positive success marker")
            if c["name"] == self.target and not c.get("failure", "").strip():
                raise ValueError("The target check needs the original failure marker")
            validate_evidence(c)
            if "control" in c:
                _validate_control(c, self.protected)
        names = [c["name"] for c in self.checks]
        if len(names) != len(set(names)) or self.target not in names:
            raise ValueError("Select a unique target check")
        self.recommendation_only = any("junit" not in c and "artifact" not in c for c in self.checks)

    def permits(self, path):
        return (any(fnmatch.fnmatchcase(path, p) for p in self.editable)
                and not any(fnmatch.fnmatchcase(path, p) for p in self.protected))


def apply_patch(directory, patch, contract, revision, *, changes=None):
    if not isinstance(patch, str) or not 1 <= len(patch.encode()) <= 48000 or "\0" in patch:
        raise ValueError("Expected a bounded unified text diff")
    if re.search(r"^(?:new file mode|deleted file mode|(?:new|old) mode|rename |copy |similarity index|GIT binary patch|Binary files |[+-]{3} /dev/null)", patch, re.M):
        raise ValueError("Only edits to existing regular text files are allowed")
    raw = patch.encode()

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
    for path in dict.fromkeys(paths):
        before, after = revision.file(path), (directory / path).read_bytes()
        if before == after:
            raise ValueError("Patch makes no change")
        if path in contract.fields:
            changed = check_fields(path, before, after, contract.fields)
            if changes is not None:
                changes[path] = changed
        elif ((contract.fields and not action_policy.is_application(contract.response, path))
              or path.lower().endswith((".json", ".toml", ".yaml", ".yml", ".xml"))):
            raise UnsupportedEdit("A verified configuration edit needs explicit JSON or TOML field selectors")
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
    if failure or proc.returncode < 0 or proc.returncode in {125, 126, 127}:
        state = "unavailable"
    elif (proc.returncode == 0 and check.get("failure") and check["failure"] in output
          or proc.returncode != 0 and check["success"] in output.splitlines()):
        state = "conflicting_markers"
    elif proc.returncode == 0 and check["success"] in output.splitlines():
        state = "passed"
    elif proc.returncode != 0:
        state = "failed"
    else:
        state = "missing_success_marker"
    return {"name": check["name"], "state": state, "exit": proc.returncode, "detail": failure,
            "output": output[-3500:], "_full_output": output,
            "matches_failure": bool(check.get("failure") and check["failure"] in output)}


def _combine(states):
    if "failed" in states:
        return "failed"
    if any(s != "passed" for s in states):
        return "unknown"
    return "passed" if states else "not_applicable"


def _conditions(contract, checks):
    """Derive applicability from the operator's declarations, including checks not reached."""
    states = {"P": [], "J": [], "A": [], "K": []}
    if contract.protected or contract.fields or contract.response.get("constraints"):
        # apply_patch has checked scope, protected inputs are mounted read-only.
        states["K"].append("passed")
    for i, spec in enumerate(contract.checks):
        check = checks[i] if i < len(checks) else {}
        state = check.get("state", "unavailable")
        states["P"].append({"passed": "passed", "unavailable": "unknown"}.get(state, "failed"))
        for key, letter in (("junit", "J"), ("artifact", "A")):
            if key in spec:
                evidence = check.get("evidence", {}).get(letter, {})
                states[letter].append(evidence.get("state", "unknown"))
        if "control" in spec:
            states["K"].append(check.get("control", {}).get("state", "unknown"))
    return {key: _combine(values) for key, values in states.items()}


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
        if (any(p not in revision.entries for p in contract.fields)
                or any(not any(fnmatch.fnmatchcase(p, pat) for p in revision.entries) for pat in contract.protected)):
            raise ValueError("A declared field file or protected input is missing from this revision")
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

    def _run(self, workspace, check, budget):
        # The snapshot has no links and a patch cannot add files. Never attest a
        # report or release left in the checkout, even if a command prints PASS.
        for key in ("junit", "artifact"):
            if key in check and (workspace / check[key]["path"]).exists():
                return {"name": check["name"], "state": "unavailable",
                        "detail": "Expected a new evidence file, found an existing input"}
        return run_check(workspace, check, min(120, budget.remaining()), self.image, self.frozen)

    def _control(self, candidate, workspace, check, budget):
        """Check that the same test still detects a known defect, on a fresh copy."""
        defect = check["control"]
        missing = {"state": "unknown", "detail": "Could not apply the control defect unambiguously"}
        if defect["path"] not in self.revision.entries:
            return missing
        shutil.copytree(candidate, workspace)
        path = workspace / defect["path"]
        data, anchor = path.read_bytes(), defect["find"].encode()
        if len(data) > MAX_TEXT or data.count(anchor) != 1:
            return missing
        path.write_bytes(data.replace(anchor, defect["replace"].encode(), 1))
        run = self._run(workspace, {**check, "failure": defect["failure"]}, budget)
        if run["state"] == "unavailable":
            return {"state": "unknown", "detail": "Control check could not execute"}
        if run["state"] != "failed" or not run.get("matches_failure"):
            return {"state": "failed", "detail": "Control run did not reproduce the required failure"}
        return collect_failure(workspace, check["junit"], defect["test"], defect["failure"])

    def retry(self, budget):
        """Repeat the same checks from the same Git snapshot, with no candidate changes."""
        return self._verify(None, budget, repeat=True)

    def run(self, patch, budget, *, source_lines=None):
        return self._verify(patch, budget, repeat=False, source_lines=source_lines)

    def _verify(self, patch, budget, *, repeat, source_lines=None):
        with tempfile.TemporaryDirectory(prefix="ci-open-check-") as tmp:
            root = Path(tmp)
            candidate = root / "candidate"
            shutil.copytree(self.baseline, candidate)
            changed, fields = [], {}
            report = {"checks": [], "passed": False}
            if patch is not None:
                if self.contract.recommendation_only:
                    raise UnsupportedEdit("A success marker alone cannot verify a repair")
                changed = apply_patch(candidate, patch, self.contract, self.revision, changes=fields)
                if self.contract.response:
                    action, reason = action_policy.change_action(self.contract, changed)
                    report.update(action=action, reason=reason)
                    if action == "recommend":
                        path = changed[0]
                        report["location"] = action_policy.location(
                            path, self.revision.file(path), (candidate / path).read_bytes(), source_lines or {})
            if patch is not None or repeat:
                check_constraints(candidate, self.contract.response.get("constraints", []))
            report.update(changed=changed, fields=fields)
            checks = report["checks"]
            for i, check in enumerate(self.contract.checks):
                # Every check starts with the same clean inputs, including after a destructive build.
                workspace = root / f"check-{i}"
                shutil.copytree(candidate, workspace)
                row = self._run(workspace, check, budget)
                checks.append(row)
                if row["state"] == "unavailable":
                    break
                if (patch is None and not repeat and check["name"] == self.contract.target and "junit" in check
                        and row["state"] == "failed" and row.get("matches_failure")):
                    row["reproduction"] = collect_failure(workspace, check["junit"], None, check["failure"])
                else:
                    row["evidence"] = collect_evidence(workspace, check)
                    if (repeat and check["name"] == self.contract.target and "junit" in check
                            and row["state"] == "failed" and not row["matches_failure"]):
                        row["new_failure"] = changed_failure(workspace, check, row.get("_full_output", ""))
            if patch is None and not repeat:
                return report
            preliminary = _conditions(self.contract, checks)
            if all(preliminary[k] in {"passed", "not_applicable"} for k in ("P", "J", "A")):
                for i, check in enumerate(self.contract.checks):
                    if "control" in check:
                        checks[i]["control"] = self._control(candidate, root / f"control-{i}", check, budget)
            report["conditions"] = _conditions(self.contract, checks)
            report["passed"] = all(v in {"passed", "not_applicable"} for v in report["conditions"].values())
            return report
