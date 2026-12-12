"""Replay the same public investigation protocol across response decisions."""
import argparse
import contextlib
import hashlib
import io
from pathlib import Path

from ci_agent import open_cli
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from ci_agent.open_verify import Verifier
from . import action_java, action_money, action_service, graph_pilot, open_pilot, open_transfer

# Expected outcomes belong to the evaluator, not the policy.
# status, unchanged retries, candidate attempts
EXPECTED = {
    "archive": ("verified_repair", 0, 1),
    "jar": ("verified_repair", 0, 1),
    "java": ("verified_repair", 0, 2),
    "transient": ("retry_succeeded", 1, 0),
    "persistent": ("retry_failed", 1, 0),
    "denied": ("action_blocked", 0, 0),
    "no_signal": ("action_blocked", 0, 0),
    "no_budget": ("action_blocked", 0, 0),
    "compound": ("recommendation", 1, 1),
    "money": ("recommendation", 0, 1),
    "ambiguous": ("needs_clarification", 0, 0),
}


def prepare(folder, scenario):
    if scenario == "archive":
        open_pilot.prepare(folder, scenario)
        contract = read_json(folder / "contract.json")
        contract["response"] = {"requirement": "The release must be a gzip-compressed tar archive."}
        write_json(folder / "contract.json", contract)
    elif scenario == "jar":
        open_transfer.prepare(folder, "c")
        graph_pilot.write_graph(folder)
        contract = read_json(folder / "contract.json")
        contract["response"] = {"requirement": "Consume the exact artifact named by the public project contract."}
        write_json(folder / "contract.json", contract)
        patch = Revision(folder / "project").git("diff", "HEAD", "HEAD^", "--", "ci.json").decode()
        write_json(folder / "replay.json", [*read_json(graph_pilot.REPLAY), {
            "kind": "propose", "cause": "Obsolete name in the consumer", "patch": patch,
            "evidence": [{"id": f"E{i}", "line": 1} for i in range(1, 5)]}])
    elif scenario == "java":
        action_java.prepare(folder)
    elif scenario in ("money", "ambiguous"):
        action_money.prepare(folder, ambiguous=scenario == "ambiguous")
    else:
        action_service.prepare(folder, "transient" if scenario == "no_budget" else scenario)


def investigate(folder, scenario, image=None):
    parser = argparse.ArgumentParser()
    open_cli.add_arguments(parser.add_subparsers())
    args = ["investigate-open", "--project", str(folder / "project"), "--contract", str(folder / "contract.json"),
            "--replay", str(folder / "replay.json"), "--out", str(folder / "result")]
    if image:
        args.extend(["--image", image])
    if scenario == "no_budget":
        args += ["--max-retries", "0"]
    if scenario == "jar":
        args += ["--graph", str(folder / "graph.json"), "--policy", "adaptive", "--symptom", open_transfer.SYMPTOM]
        for stage in open_transfer.STAGES:
            args += ["--log", str(folder / "logs" / (stage + ".log"))]
    if scenario == "transient":
        args += ["--max-reruns", "0"]  # A retry cannot use the candidate budget.
    verifier = action_service.ServiceVerifier if (folder / "service.json").is_file() else Verifier
    with contextlib.redirect_stdout(io.StringIO()):
        return open_cli.execute(parser.parse_args(args), verifier_type=verifier)


def evaluate(folder, scenario, code, image=None):
    out = folder / "result"
    report = read_json(out / "investigation.json")
    revision = Revision(folder / "project")
    status, retries, runs = EXPECTED[scenario]
    attempts = report["attempts"]
    usage = report["usage"]
    patch = out / "verified.patch"
    match = (report["status"] == status and report["context"]["sha"] == revision.sha
             and code == int(status not in {"verified_repair", "recommendation", "retry_succeeded"})
             and usage["retries"] == len(report["retries"]) == retries
             and usage["verification_runs"] == len(attempts) == runs
             and all(r["sha"] == revision.sha for r in report["retries"])
             and patch.exists() == (status == "verified_repair"))
    if match and patch.exists():
        match = hashlib.sha256(patch.read_bytes()).hexdigest() == attempts[-1]["sha256"]
    if scenario == "jar":
        match = (match and report["diagnosis"]["location"] == "consume"
                 and attempts[0]["verification"]["conditions"]["A"] == "passed")
    elif scenario == "java":
        match = match and "constraint" in attempts[0].get("rejected", "") and not attempts[0].get("verification")
    elif scenario == "money":
        # The public investigation has already ended. Keep this score outside its report.
        evaluation = action_money.evaluate(folder, image)
        write_json(folder / "evaluation.json", evaluation)
        match = match and evaluation["passed"] and read_json(out / "investigation.json") == report
    elif scenario == "ambiguous":
        match = match and report.get("question") == action_money.QUESTION and "recommendation" not in report
    elif scenario == "compound":
        match = (match and report.get("compound") and len(report["findings"]) == 2
                 and report["observations"]["E2"]["args"]["name"] == "@retry1/limit")
    if status == "recommendation":
        item = report.get("recommendation", {})
        match = match and item.get("file") in revision.entries and item["start"] >= 1 and item["checks"]
    return {"scenario": scenario, "status": report["status"], "retries": usage["retries"],
            "candidates": usage["verification_runs"], "actions": [d["action"] for d in report["actions"]],
            "match": bool(match and not revision.git("status", "--porcelain"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", help="local image with Python and JDK 21")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    rows = []
    for scenario in EXPECTED:
        folder = args.out / scenario
        prepare(folder, scenario)
        code = investigate(folder, scenario, args.image)
        row = evaluate(folder, scenario, code, args.image)
        rows.append(row)
        print(scenario, row["status"], "OK" if row["match"] else "MISMATCH", flush=True)
        write_json(args.out / "summary.json", rows)
    return int(any(not row["match"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
