"""Replay evidence from one GitHub Actions run using the authenticated gh CLI."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from .observations import read_json


def gh(*arguments):
    result = subprocess.run(["gh", *arguments], capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "gh failed")
    return result.stdout


def run_evidence(repository, run_id, attempt=None, case=None):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) or run_id < 1:
        raise ValueError("Expected OWNER/REPO and a positive Actions run ID")
    run = json.loads(gh("api", f"repos/{repository}/actions/runs/{run_id}"))
    attempt = attempt if attempt is not None else run["run_attempt"]
    if not 1 <= attempt <= run["run_attempt"]:
        raise ValueError("Attempt number is outside the run history")
    if case is not None and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", case):
        raise ValueError("Invalid case ID")
    prefix = "ci-series" if case else "ci-evidence"
    name = f"{prefix}-{run_id}-{attempt}"
    with tempfile.TemporaryDirectory(prefix="ci-actions-") as directory:
        gh("run", "download", str(run_id), "--repo", repository, "--name", name, "--dir", directory)
        if case is not None:
            file = Path(directory) / case / "original" / "evidence.json"
            evidence_files = [file] if file.is_file() else []
        else:
            evidence_files = list(Path(directory).rglob("evidence.json"))
        if len(evidence_files) != 1:
            raise ValueError("Expected one original evidence.json in the run artifact")
        evidence = read_json(evidence_files[0])
    origin = evidence["run"]
    if (str(origin.get("repository")).lower(), origin.get("id"), origin.get("attempt"), origin.get("sha")) != (
            repository.lower(), str(run_id), str(attempt), run["head_sha"]):
        raise ValueError("Evidence does not belong to the requested repository, run, attempt and revision")
    return evidence
