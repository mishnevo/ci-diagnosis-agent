"""Audit the evaluation cohort offline, before any model sees the incidents.

python -m experiments.cohort [private.json] [--checkouts DIR] [--out report.json] [--require-ready]
Without an input the report shows the unfilled quotas. A private input is
{"version": 1, "development": [], "main": []}. Both lists contain objects
with id, project (a stable group including forks), repository (HTTPS GitHub
or GitLab URL, or local/<name>), family and sha (full incident commit).
Development extends the permanent exclusions in cohort_plan.json.

Main rows also declare source (bench or historical) and category (C1 to C5).
Historical rows require a run_url for that project and a local Git checkout
DIR/<id> with matching origin and incident commit. This validates metadata,
not the run's remote status or reproduction. Those require separate evidence.
Keep this input outside the inspected repositories and model prompts. The
aggregate report has no incident labels, solution commits or tests.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name("cohort_plan.json").read_text(encoding="utf-8"))
COMMON = {"id", "project", "repository", "family", "sha"}
SPLITS = ("development", "main")
NAME = r"[a-z0-9][a-z0-9._-]{0,99}"


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _repository(value):
    repo = value.lower().removesuffix("/").removesuffix(".git")
    if not re.fullmatch(rf"(?:local|https://github\.com/{NAME}|https://gitlab\.com(?:/{NAME})+)/{NAME}", repo):
        raise ValueError("Expected a repository URL or local/<name>")
    return repo


def _normalize(row, split):
    if not isinstance(row, dict) or not all(isinstance(v, str) and v.isascii() for v in row.values()):
        raise ValueError("Expected a row of ASCII metadata identifiers")
    fields = set(COMMON)
    if split == "main":
        fields.update(("source", "category"))
        if row.get("source") == "historical":
            fields.add("run_url")
        if any(row.get(k) not in PLAN[k] for k in ("category", "source")):
            raise ValueError("Invalid source or category")
    if set(row) != fields:
        raise ValueError("Unexpected or missing cohort fields")
    row = row.copy()
    for key in ("id", "project", "family"):
        if not re.fullmatch(NAME, row[key]):
            raise ValueError(f"Use a short lowercase identifier for {key}")
    row["repository"] = _repository(row["repository"])
    if not re.fullmatch(r"[0-9a-f]{40}", row["sha"]) or not int(row["sha"], 16):
        raise ValueError("Expected the full lowercase incident commit SHA")
    if "run_url" in row:
        repo = row["repository"]
        suffix = "actions/runs" if repo.startswith("https://github.com/") else "-/(?:pipelines|jobs)"
        row["run_url"] = row["run_url"].lower()
        if not repo.startswith("https://") or not re.fullmatch(
                rf"{re.escape(repo)}/{suffix}/[1-9][0-9]*", row["run_url"]):
            raise ValueError("Expected a CI run URL in the same repository")
    return row


def _has_commit(root, row):
    if root is None:
        return False
    repo = root / row["id"]
    if not repo.is_dir():
        return False
    git_dir = repo / ".git" if (repo / ".git").is_dir() else repo

    def query(*args):
        # Use only local objects, even in a partial clone. Never follow a parent checkout.
        env = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
               "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "", "GIT_NO_REPLACE_OBJECTS": "1"}
        return subprocess.check_output(["git", "--git-dir", str(git_dir), *args], timeout=10, text=True,
                                       env=env, stderr=subprocess.DEVNULL).strip()

    try:
        origin = query("config", "--local", "--get", "remote.origin.url")
        origin = re.sub(r"^git@(github\.com|gitlab\.com):", r"https://\1/", origin)
        return (_repository(origin) == row["repository"]
                and query("cat-file", "-t", row["sha"]) == "commit")
    except (ValueError, OSError, subprocess.SubprocessError):
        return False


def _validate_split(data):
    if (not isinstance(data, dict) or set(data) != {"version", *SPLITS}
            or type(data["version"]) is not int or data["version"] != PLAN["version"]
            or not all(isinstance(data[k], list) for k in SPLITS)):
        raise ValueError("Expected a version 1 cohort with development and main lists")
    reserved = PLAN["development"]
    used = {"repository": set(reserved["repositories"]), "project": set(reserved["projects"]),
            "family": set(reserved["families"]), "sha": set(reserved["revisions"].values())}
    ids, commits, runs, projects = set(), set(), set(), {}
    rows = {k: [] for k in SPLITS}
    for split in SPLITS:
        for item in data[split]:
            row = _normalize(item, split)
            if row["id"] in ids:
                raise ValueError("Duplicate case id")
            ids.add(row["id"])
            if split == "development":
                for key in used:
                    used[key].add(row[key])
            else:
                for key in used:
                    if row[key] in used[key]:
                        raise ValueError(f"Development overlap in {key}")
                if row["sha"] in commits or row.get("run_url") in runs:
                    raise ValueError("Duplicate incident revision or run")
                commits.add(row["sha"])
                if "run_url" in row:
                    runs.add(row["run_url"])
            if projects.setdefault(row["repository"], row["project"]) != row["project"]:
                raise ValueError("Repository belongs to multiple project groups")
            rows[split].append(row)
        rows[split].sort(key=lambda r: r["id"])
    return rows


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit(data, checkouts=None):
    """Return a project-level inventory and a lock digest only for a complete, disjoint cohort."""
    rows = _validate_split(data)
    main = rows["main"]
    quotas = {}
    for key in ("source", "category"):
        counts = Counter(row[key] for row in main)
        quotas[key] = {k: {"target": n, "count": counts[k], "missing": max(0, n - counts[k]),
                           "excess": max(0, counts[k] - n)} for k, n in PLAN[key].items()}
    unverified = sum(row["source"] == "historical" and not _has_commit(checkouts, row) for row in main)
    ready = not unverified and all(q["target"] == q["count"] for group in quotas.values() for q in group.values())
    return {"version": PLAN["version"], "ready": ready, "cases": len(main),
            "target": sum(PLAN["source"].values()), "quotas": quotas,
            "projects": dict(Counter(row["project"] for row in main)),
            "unverified_historical_commits": unverified, "plan_sha256": _hash(PLAN),
            "cohort_sha256": _hash({"plan": PLAN, **rows}) if ready else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--checkouts", type=Path)
    parser.add_argument("--out", type=Path, help="new aggregate report, stdout by default")
    parser.add_argument("--require-ready", action="store_true", help="exit 1 on incomplete quotas or missing commits")
    args = parser.parse_args(argv)
    try:
        data = (json.loads(args.manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique)
                if args.manifest else {"version": 1, "development": [], "main": []})
        report = audit(data, args.checkouts)
        result = json.dumps(report, indent=2, ensure_ascii=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                print(result, file=stream)
        else:
            print(result)
        return int(args.require_ready and not report["ready"])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
