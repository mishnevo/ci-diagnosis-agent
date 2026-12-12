"""Prepare three independent Git incidents and their evidence for investigate-open."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ci_agent.observations import read_json, write_json
from examples.transfer.pipeline import stage
from experiments.transfer_cases import TEMPLATE, prepare as prepare_transfer

STAGES = ("produce", "publish", "receive", "consume")
PROTECTED = ("contract.json", "pipeline.py", "service.properties")
SYMPTOM = "JAR not found"

# Only the external verifier gets this check. It uses the public project contract,
# so changing all three names to the same obsolete version cannot pass.
CHECK = """\
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from pipeline import stage

expected = json.loads(Path("contract.json").read_text())["artifact"]
with TemporaryDirectory() as work:
    records = [stage(op, Path("."), Path(work)) for op in ("produce", "publish", "receive", "consume")]
    consumer = records[-1]
    if consumer["status"] == "missing":
        raise SystemExit("JAR not found")
    digests = [record["inventory"].get(expected) for record in records]
    if (consumer["status"] != "passed" or consumer["requested"] != expected
            or not all(digests) or len(set(digests)) != 1):
        raise SystemExit("Artifact does not match the project contract")
    # Export the actual consumer input before deleting the pipeline workspace.
    with open("release.jar", "xb") as output:
        output.write((Path(work) / "received" / expected).read_bytes())
print("PASS artifact transfer")
"""


def _git(project, *args):
    # A fixture must not inherit the caller's Git index, signing settings or identity.
    env = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "Pilot"
        env[f"GIT_{role}_EMAIL"] = "pilot@example.invalid"
        env[f"GIT_{role}_DATE"] = "2026-01-01T00:00:00Z"
    subprocess.run(["git", *args], cwd=project, env=env, check=True, timeout=15)


def _record(project, logs):
    """Keep the original CLI output, with one shared handoff and no build files in Git."""
    with tempfile.TemporaryDirectory(prefix="ci-transfer-") as work:
        for op in STAGES:
            result = subprocess.run([sys.executable, "-I", "pipeline.py", op, "--project", ".", "--work", work],
                                    cwd=project, capture_output=True, text=True, timeout=15)
            if op == "consume":
                if result.returncode != 1 or SYMPTOM not in result.stdout.splitlines():
                    raise RuntimeError(f"Consumer did not reproduce {SYMPTOM!r}: {result.stderr or result.stdout}")
            else:
                result.check_returncode()
            (logs / f"{op}.log").write_text(result.stdout, encoding="utf-8")


def prepare(folder: Path, slot: str):
    """Create a two-commit repository, attached stage logs and an operator-owned contract."""
    if slot not in ("a", "b", "c"):
        raise ValueError("Expected a transfer slot a, b or c")
    project, logs = folder / "project", folder / "logs"
    project.mkdir(parents=True)
    logs.mkdir()
    # Copy only the public inputs. Local caches and evaluator files never enter either revision.
    for name in ("ci.json", *PROTECTED):
        shutil.copyfile(TEMPLATE / name, project / name)
    _git(project, "init", "-q", "--initial-branch=main")
    _git(project, "add", "--", "ci.json", *PROTECTED)
    _git(project, "commit", "-qm", "Reference revision")
    # The fixture uses fixed ZipInfo timestamps and a stable entry order.
    spec = read_json(project / "contract.json")
    with tempfile.TemporaryDirectory(prefix="ci-reference-") as work:
        reference = stage("produce", project, Path(work))["inventory"][spec["artifact"]]
    with tempfile.TemporaryDirectory(prefix="ci-input-") as tmp:
        sample = Path(tmp) / "project"
        prepare_transfer(slot, sample)
        shutil.copyfile(sample / "ci.json", project / "ci.json")
    _git(project, "commit", "-qm", "Prepare revision", "--", "ci.json")
    _record(project, logs)
    write_json(folder / "contract.json", {
        "target": "consume", "editable": ["ci.json"], "protected": list(PROTECTED),
        "fields": {"ci.json": [["build_name"], ["publish_name"], ["consume_name"]]},
        "checks": [{"name": "consume", "argv": ["python3", "-B", "-c", CHECK],
                    "success": "PASS artifact transfer", "failure": SYMPTOM,
                    "artifact": {"path": "release.jar", "sha256": reference,
                                 "members": ["META-INF/MANIFEST.MF", spec["resource"]]}}],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the three incidents")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for number, slot in enumerate(("a", "b", "c"), 1):
        prepare(args.out / f"{number:02d}", slot)


if __name__ == "__main__":
    main()
