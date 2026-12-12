"""Exercise rejection paths and a two-step repair with real sandboxed checks and Replay."""
import argparse
import difflib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from ci_agent.observations import read_json, write_json
from . import open_pilot, open_transfer

# Simulate a broken test launcher on the corrected archive. The initial failure
# still comes from the real test. Only the operator's fixture supplies commands.
LAUNCHER = """\
import os
import sys
from pathlib import Path
if 'format = "zip"' in Path('ci/package.toml').read_text():
    os.execvp('python3', ['python3', '-B', 'tests/check.py', 'consumer'])
if sys.argv[1] != 'marker':
    outcome = '<skipped/>' if sys.argv[1] == 'skip' else ''
    Path('report.xml').write_text('<testsuite><testcase classname="ContractTest" name="test_consumer">'
                                  + outcome + '</testcase></testsuite>')
print('PASS downstream reads release')
"""


def diff(path, before, after):
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        fromfile="a/" + path, tofile="b/" + path))


def jar_case(folder, scenario):
    """The build name and consumer name are both stale. The second error survives the first fix."""
    open_transfer.prepare(folder, "a")
    project = folder / "project"
    path = project / "ci.json"
    values = read_json(path)
    values["consume_name"] = values["build_name"]
    write_json(path, values)
    rules = "config/checkstyle.xml"
    (project / "config").mkdir()
    shutil.copyfile(Path(__file__).resolve().parents[1] / "examples/refunds" / rules, project / rules)
    open_transfer._git(project, "add", "--", "ci.json", rules)
    open_transfer._git(project, "commit", "-qm", "Prepare combined incident")
    contract = read_json(folder / "contract.json")
    contract["protected"].append(rules)
    before = path.read_text()
    expected = values["publish_name"]
    partial = {**values, "build_name": expected}
    complete = {**partial, "consume_name": expected}

    def inspect(name):
        return {"kind": "inspect", "tool": "log", "args": {"name": name + "/consume"},
                "hypothesis": "Check delivery", "expect": "A consumer failure"}

    def proposal(config, ref, cause):
        return {"kind": "propose", "evidence": [{"id": ref, "line": 1}], "cause": cause,
                "patch": diff("ci.json", before, json.dumps(config, indent=2) + "\n")}

    final = proposal(complete, "E1", "Two stale names")
    turns = [inspect("@original"), final]
    if scenario == "two_causes":
        first = proposal(partial, "E1", "Obsolete name at build")
        turns = [inspect("@original"), first, inspect("@candidate1"), proposal(complete, "E2", "Two stale names")]
    elif scenario == "checkstyle":
        text = (project / rules).read_text()
        weakened = text.replace('value="false"', 'value="true"')
        if text == weakened:
            raise RuntimeError("The Checkstyle fixture no longer contains the expected rule")
        final["patch"] += diff(rules, text, weakened)
    elif scenario == "substitution":
        contract["checks"][0]["argv"][-1] += (
            "\nfrom zipfile import ZipFile\n"
            "with ZipFile('release.jar', 'w') as z:\n"
            "    z.writestr('META-INF/MANIFEST.MF', b'Manifest-Version: 1.0\\r\\n\\r\\n')\n"
            "    z.writestr('service.properties', b'revision=substitute')\n")
    else:
        raise ValueError("Unknown JAR scenario")
    write_json(folder / "contract.json", contract)
    write_json(folder / "replay.json", turns)


def prepare(folder, scenario):
    if scenario in ("substitution", "checkstyle", "two_causes"):
        return jar_case(folder, scenario)
    open_pilot.prepare(folder, "archive")
    contract = read_json(folder / "contract.json")
    target = contract["checks"][0]
    if scenario == "different_failure":
        target["failure"] = "release.tgz missing or empty"
    elif scenario in ("skip", "marker", "insensitive"):
        target["argv"] = ["python3", "-B", "-c", LAUNCHER, scenario]
    else:
        raise ValueError("Unknown archive scenario")
    write_json(folder / "contract.json", contract)


EXPECTED = {
    "different_failure": ("not_reproduced", {}),
    "skip": ("verification_failed", {"P": "passed", "J": "failed"}),
    "marker": ("verification_unavailable", {"P": "passed", "J": "unknown"}),
    "insensitive": ("verification_failed", {"P": "passed", "J": "passed", "K": "failed"}),
    "substitution": ("verification_failed", {"P": "passed", "A": "failed"}),
    "checkstyle": ("verification_failed", {}),
    "two_causes": ("verified_repair", {"P": "passed", "A": "passed", "K": "passed"}),
}


def evaluate(folder, scenario, code):
    out = folder / "result"
    report = read_json(out / "investigation.json")
    attempts = report["attempts"]
    conditions = [a.get("verification", {}).get("conditions", {}) for a in attempts]
    status, required = EXPECTED[scenario]
    verified = status == "verified_repair"
    match = (report["status"] == status and code == int(not verified)
             and (out / "verified.patch").exists() == verified
             and not open_pilot.git(folder / "project", "status", "--porcelain")
             and required.items() <= (conditions[-1] if attempts else {}).items())
    if scenario == "different_failure":
        match = match and not attempts and not report["usage"]["model_calls"]
    elif scenario == "checkstyle":
        match = match and len(attempts) == 1 and "protected" in attempts[0].get("rejected", "")
    elif scenario == "two_causes":
        match = (match and len(attempts) == 2 and conditions[0]["P"] == "failed"
                 and report["observations"]["E2"]["args"]["name"] == "@candidate1/consume"
                 and (out / "verified.patch").read_text() == attempts[1]["patch"])
    return {"scenario": scenario, "status": report["status"], "conditions": conditions, "match": match}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", help="locally available verifier image")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    rows = []
    for scenario in EXPECTED:
        folder = args.out / scenario
        prepare(folder, scenario)
        cmd = [sys.executable, "-m", "ci_agent", "investigate-open", "--project", str(folder / "project"),
               "--contract", str(folder / "contract.json"), "--replay", str(folder / "replay.json"),
               "--out", str(folder / "result"), "--max-reruns", "2" if scenario == "two_causes" else "1"]
        if args.image:
            cmd.extend(["--image", args.image])
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, check=False)
        row = evaluate(folder, scenario, result.returncode)
        print(scenario, row["status"], "OK" if row["match"] else "MISMATCH")
        rows.append(row)
    write_json(args.out / "summary.json", rows)
    return int(any(not row["match"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
