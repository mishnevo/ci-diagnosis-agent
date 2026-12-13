"""Capture selected jobs and private ZIPs from one GitHub Actions attempt, without a model."""

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ci_agent.actions_transfer import ActionsAPI
from ci_agent.graph_sources import _Unknown, _archive
from ci_agent.investigation import Budget, Unavailable
from ci_agent.open_sources import MAX_BLOB, RunEvidence, clean


def _binding(value):
    match = re.fullmatch(r"([a-zA-Z_][a-zA-Z0-9_-]{0,95})=([1-9][0-9]{0,19})", value)
    if not match or clean(match[1]) != match[1]:
        raise argparse.ArgumentTypeError("Use WORKFLOW_JOB_ID=NUMERIC_ID")
    return match[1], int(match[2])


def _write(path, data):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        stream.write(data)


def _artifact(source, artifact_id, producer_log):
    from ci_agent.workflow_graph import upload_line

    source.names()
    meta = source.catalog.get(str(artifact_id), {})
    name = meta.get("name")
    origin = meta.get("workflow_run") or {}
    # RunEvidence filters by the attempt time window. A run listing alone does
    # not attest which job produced the ZIP, so also require its upload receipt.
    if (meta.get("id") != artifact_id or origin.get("id") != source.run or origin.get("head_sha") != source.sha
            or not isinstance(name, str) or not name or name != name.strip() or len(name) > 256 or not name.isprintable()
            or clean(name) != name or not re.fullmatch(r"sha256:[0-9a-f]{64}", meta.get("digest") or "")
            or not upload_line(producer_log, name, artifact_id)):
        raise Unavailable("Expected a pinned archive and a matching upload receipt in the selected job")
    data = source.archive(str(artifact_id))  # Verifies the GitHub digest before reading any ZIP members.
    try:
        _archive(data)
    except (_Unknown, BadZipFile, ValueError, RuntimeError, EOFError, zlib.error) as exc:
        raise Unavailable("Invalid artifact ZIP inventory") from exc
    return name, data


def capture(args):
    jobs = dict(args.job)
    if (len(jobs) != len(args.job) or len(set(jobs.values())) != len(jobs)
            or len({i for _, i in args.artifact}) != len(args.artifact)
            or any(producer not in jobs for producer, _ in args.artifact)
            or not 1 <= len(jobs) + len(args.artifact) <= 64):
        raise Unavailable("Expected up to 64 distinct job and artifact bindings with selected producers")
    if (not re.fullmatch(r"[a-f0-9]{40}", args.sha) or min(args.run, args.attempt) < 1
            or clean(args.repo) != args.repo):
        raise Unavailable("Expected a repository, full commit SHA, positive run and attempt IDs")
    kit = ActionsAPI(args.repo, Budget(max_api_calls=80, max_model_calls=0))
    scope = {"repository": args.repo, "sha": args.sha, "run": args.run, "attempt": args.attempt}
    result = {"version": 1, "scope": scope, "jobs": {}, "artifacts": {}}
    out = args.out
    out.mkdir(mode=0o700, parents=True)
    total = 0

    def save(path, identifier, data):
        nonlocal total
        total += len(data)
        if not data or len(data) > MAX_BLOB or total > 4 * MAX_BLOB:
            raise Unavailable("Empty evidence or capture exceeds the byte limit")
        _write(out / path, data)
        return {"id": identifier, "scope": scope, "path": path, "sha256": hashlib.sha256(data).hexdigest()}

    try:
        # Keep raw ZIPs private even if an operator chooses a directory inside a Git worktree.
        _write(out / ".gitignore", b"*\n")
        source = RunEvidence(kit, args.repo, args.run, args.attempt, args.sha)
        if not isinstance(source.workflow, str) or not re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", source.workflow):
            raise Unavailable("Missing workflow path for selected attempt")
        result["workflow"] = source.workflow
        (out / "jobs").mkdir(mode=0o700)
        logs = {}
        for label, job_id in jobs.items():
            meta = source.jobs.get(str(job_id), {})
            if (meta.get("id") != job_id or meta.get("status") != "completed"
                    or meta.get("conclusion") not in {"failure", "success"}
                    or type(meta.get("run_attempt", args.attempt)) is not int):
                raise Unavailable("Selected job unavailable or incomplete in this attempt")
            log = clean(source.log(str(job_id)).decode("utf-8-sig", errors="replace"))
            if not log.strip() or "\0" in log:
                raise Unavailable("Expected a nonempty text log")
            result["jobs"][label] = save(f"jobs/{job_id}.log", job_id, log.encode())
            result["jobs"][label]["conclusion"] = meta["conclusion"]
            if any(producer == label for producer, _ in args.artifact):
                logs[label] = log
        if args.artifact:
            (out / "artifacts").mkdir(mode=0o700)
        for producer, artifact_id in args.artifact:
            name, data = _artifact(source, artifact_id, logs[producer])
            if name in result["artifacts"]:
                raise Unavailable("Ambiguous artifact name")
            record = save(f"artifacts/{artifact_id}.zip", artifact_id, data)
            result["artifacts"][name] = {**record, "job": producer}
        _write(out / "evidence.json", (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode())
    except BaseException:
        # The directory was exclusively created by this invocation.
        shutil.rmtree(out)
        raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, metavar="OWNER/REPO")
    parser.add_argument("--sha", required=True, help="exact commit SHA of the incident")
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--job", action="append", type=_binding, required=True, metavar="WORKFLOW_JOB_ID=JOB_ID")
    parser.add_argument("--artifact", action="append", type=_binding, default=[], metavar="PRODUCER_JOB_ID=ARTIFACT_ID")
    parser.add_argument("--out", type=Path, required=True, help="new private directory for evidence.json and attachments")
    args = parser.parse_args(argv)
    try:
        result = capture(args)
    except FileExistsError:
        parser.error("Choose a new private output directory")
    except (ValueError, KeyError, TypeError, AttributeError, OSError, Unavailable, http.client.HTTPException) as exc:
        # Never reproduce API bodies, storage URLs or job logs in the command output.
        parser.error(str(exc) if isinstance(exc, Unavailable) else f"Cannot capture these inputs ({type(exc).__name__})")
    print(f'Captured {len(result["jobs"])} job logs and {len(result["artifacts"])} private archives.')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
