"""Private T13 inputs. Read only the selected Git blobs, never a project worktree."""
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from ci_agent.open_sources import MAX_BLOB, clean, relative
from ci_agent.workflow_graph import _workflow
from .cohort import NAME, _unique


def require(condition, message):
    if not condition:
        raise ValueError(message)


def directory(path):
    require(not path.is_symlink() and path.is_dir(), "Expected an ordinary directory")
    return path


def read(path, limit=MAX_BLOB):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= limit,
            f"Missing, linked or oversized input: {path.name}")
    return path.read_bytes()


def metadata(path):
    value = json.loads(read(path).decode(), object_pairs_hook=_unique)
    require(isinstance(value, dict), "Expected a JSON object")
    return value


def files(root):
    """Portable regular files. Control overlays later inherit Git modes."""
    result = {}
    for entry in directory(root).rglob("*"):
        require(not entry.is_symlink(), "No linked inputs")
        if not entry.is_dir():
            result[relative(entry.relative_to(root).as_posix())] = (0o644, read(entry))
    require(result and len(result) <= 256, "Expected 1 to 256 input files")
    return result


def control_overlay(root, reference):
    """Only replace selected files, preserving the reference permissions."""
    changes = {}
    for path, (_, data) in files(root).items():
        require(path in reference and data != reference[path][1],
                "Each control file must change an existing reference file")
        changes[path] = (reference[path][0], data)
    return changes


def materialize(snapshot, root):
    for name, (mode, content) in snapshot.items():
        dest = root / relative(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        dest.chmod(mode)


def inventory(snapshot):
    return {path: [mode, hashlib.sha256(data).hexdigest()] for path, (mode, data) in snapshot.items()}


def _git(root, *args, data=None):
    env = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "", "GIT_NO_REPLACE_OBJECTS": "1"}
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "Pilot"
        env[f"GIT_{role}_EMAIL"] = "pilot@example.invalid"
        env[f"GIT_{role}_DATE"] = "2026-01-01T00:00:00Z"
    return subprocess.check_output(["git", "-C", str(root), *args], input=data, timeout=20,
                                   env=env, stderr=subprocess.DEVNULL)


def bench_commit(snapshot, project=None):
    """Stable root commit. Keep labels and project names out of the SHA to detect duplicate inputs."""
    if project is None:
        with tempfile.TemporaryDirectory() as work:
            return bench_commit(snapshot, Path(work))
    require(not list(directory(project).iterdir()), "Expected an empty project directory")
    _git(project, "init", "-q", "--template=", "--object-format=sha1")
    index = bytearray()
    for path, (mode, data) in sorted(snapshot.items()):
        oid = _git(project, "hash-object", "-w", "--stdin", data=data).decode().strip()
        index.extend(f"100{mode:o} {oid}\t{relative(path)}\0".encode())
    _git(project, "update-index", "-z", "--index-info", data=index)
    tree = _git(project, "write-tree").decode().strip()
    sha = _git(project, "commit-tree", tree, "-m", "Project snapshot").decode().strip()
    _git(project, "update-ref", "HEAD", sha)
    return sha


def _snapshot(project, sha, paths):
    require(_git(project, "cat-file", "-t", sha) == b"commit\n", "Expected a commit")
    result = {}
    for path in paths:
        entry = _git(project, "ls-tree", "-lz", sha, "--", ":(literal)" + relative(path))
        fields, _, name = entry.partition(b"\t")
        require(name == path.encode() + b"\0", "Missing or ambiguous Git entry")
        mode, kind, oid, size = fields.split()
        require(kind == b"blob" and mode in (b"100644", b"100755") and int(size) <= MAX_BLOB,
                "Expected a bounded regular Git file")
        data = _git(project, "cat-file", "blob", oid.decode())
        require(len(data) == int(size), "Incomplete Git blob")
        result[path] = (int(mode, 8) & 0o777, data)
    return result


def historical(root, case):
    """Cross-check a curator's GitHub receipt, log excerpts and local objects. No API access."""
    project = directory(root / "project")
    directory(project / ".git")
    repo, workflow = case["repository"], relative(case["workflow"])
    require(re.fullmatch(f"{NAME}/{NAME}", repo.lower()) and re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", workflow),
            "Expected an owner/repository and a workflow")
    paths = case["files"]
    require(isinstance(paths, list) and 1 <= len(paths) <= 256 and len(paths) == len(set(paths))
            and case["path"] in paths, "Expected distinct files including the changed location")
    receipt = metadata(root / "hosted.json")
    require(set(receipt) == {"repository", "workflow", "bad", "fix"}
            and (receipt["repository"], receipt["workflow"]) == (repo, workflow), "Wrong hosted workflow")
    records, snapshots = {"hosted": receipt}, []
    for side, log_name, conclusion in (("bad", "failed.log", "failure"), ("fix", "passed.log", "success")):
        ref, job = case[side], receipt[side]
        require(set(ref) == {"sha", "run", "attempt", "job", "marker"}
                and re.fullmatch("[0-9a-f]{40}", ref["sha"])
                and all(type(ref[k]) is int and ref[k] > 0 for k in ("job", "run", "attempt"))
                and isinstance(ref["marker"], str) and ref["marker"].strip(), "Invalid historical reference")
        # A matrix display name is not the YAML key. The curator must attest
        # the binding for both attempts independently of the case declaration.
        require(isinstance(job, dict) and isinstance(job.get("name"), str) and job["name"].strip()
                and job == {**ref, "job_key": case["job"], "name": job["name"], "conclusion": conclusion}
                and all(type(job[k]) is int for k in ("job", "run", "attempt")), "Job receipt mismatch")
        data = read(root / log_name)
        log = data.decode("utf-8-sig")
        require(log == clean(log) and ref["sha"] in log and ref["marker"] in log,
                "Expected a sanitized excerpt with checkout SHA and diagnostic")
        records[log_name] = hashlib.sha256(data).hexdigest()
        snapshot = _snapshot(project, ref["sha"], paths)
        config = snapshot if workflow in snapshot else _snapshot(project, ref["sha"], [workflow])
        require(case["job"] in _workflow(config[workflow][1].decode("utf-8-sig")), "Workflow lacks declared job")
        snapshots.append(snapshot)
    require(receipt["bad"]["name"] == receipt["fix"]["name"]
            and all(case["bad"][k] != case["fix"][k] for k in ("sha", "job", "run")),
            "Expected a failure and a subsequent success of the same job")
    _git(project, "merge-base", "--is-ancestor", case["bad"]["sha"], case["fix"]["sha"])
    require(snapshots[0][case["path"]] != snapshots[1][case["path"]], "Target unchanged at reference commit")
    return *snapshots, records
