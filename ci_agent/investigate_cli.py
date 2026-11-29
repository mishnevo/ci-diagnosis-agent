"""CLI entry point for forward investigations and read-only GitHub Actions investigations."""

import json
import tempfile
from pathlib import Path

from .actions_transfer import investigate_run
from .adviser import Adviser, ChatCompletions
from .investigation import Budget
from .observations import write_json
from .python_investigation import run_python_project
from .transfer import run_local_transfer


def add_arguments(commands):
    p = commands.add_parser("investigate", help="select and execute diagnostic probes, saving a trace")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--project", type=Path)
    target.add_argument("--run", type=int, help="GitHub Actions run ID")
    p.add_argument("--profile", choices=("artifact-transfer", "python-limit"), default="artifact-transfer")
    p.add_argument("--repo", help="GitHub repository OWNER/REPO")
    p.add_argument("--attempt", type=int)
    p.add_argument("--producer-job", help="actual producing job name in the requested attempt")
    p.add_argument("--consumer-job", help="actual consuming job name in the requested attempt")
    p.add_argument("--artifact-name", help="published GitHub artifact name")
    p.add_argument("--expected-name", help="required filename inside the artifact")
    p.add_argument("--policy", choices=("adaptive", "fixed"), default="adaptive")
    p.add_argument("--provider", choices=("none", "chat-completions"), default="none")
    p.add_argument("--max-probes", type=int, default=16)
    p.add_argument("--max-api-calls", type=int, default=32)
    p.add_argument("--max-reruns", type=int, default=2)
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--reserve-seconds", type=float, default=3)
    p.add_argument("--max-model-calls", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--out", type=Path, help="new or empty output directory")


def conclusions(result):
    rows = []
    for step in result.get("rounds", [{"investigation": result}]):
        finding = step.get("investigation", {}).get("diagnosis")
        if not finding:
            continue
        row = {key: finding[key] for key in ("key", "category", "location")}
        if "candidate" in step:
            row["candidate"] = step["candidate"]
        elif "decision" in step:
            decision = step["decision"]
            row["outcome"] = decision["outcome"]
            row["action"] = {k: v for k, v in decision["action"].items() if k not in {"patch", "check"}}
        rows.append(row)
    return rows


def execute(args):
    budget = Budget(max_probes=args.max_probes, max_api_calls=args.max_api_calls, max_reruns=args.max_reruns,
                    seconds=args.seconds, reserve_seconds=args.reserve_seconds, max_model_calls=args.max_model_calls,
                    max_tokens=args.max_tokens)
    adviser = Adviser(ChatCompletions.configured()) if args.provider == "chat-completions" else None
    remote_args = [args.repo, args.producer_job, args.consumer_job, args.artifact_name, args.expected_name]
    if args.run is not None:
        if args.profile != "artifact-transfer" or not all(remote_args):
            raise ValueError("For --run supply --repo, --producer-job, --consumer-job, --artifact-name and --expected-name")
    elif any(remote_args) or args.attempt is not None:
        raise ValueError("GitHub options require --run")
    if args.out is None:
        parent = Path("results")
        parent.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="investigation-", dir=parent))
    else:
        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("--out must be new or empty")
    if args.run is not None:
        result = investigate_run(args.repo, args.run, args.attempt, args.producer_job, args.consumer_job,
                                 args.artifact_name, args.expected_name, budget, args.policy, adviser)
    elif args.profile == "python-limit":
        result = run_python_project(args.project, out, budget, args.policy, adviser)
    else:
        result = run_local_transfer(args.project, budget, args.policy, adviser)
    result["provider"] = args.provider
    result["model"] = adviser.transport.model if adviser else None
    diagnoses = conclusions(result)
    result["compound"] = len({(row["category"], row["location"]) for row in diagnoses}) > 1
    result["limits"] = {key: getattr(budget, key) for key in ("max_probes", "max_api_calls", "max_reruns",
                                                              "seconds", "reserve_seconds", "max_model_calls", "max_tokens")}
    write_json(out / "investigation.json", result)
    print(json.dumps({"status": result["status"], "diagnoses": diagnoses,
                      "report": str((out / "investigation.json").resolve()),
                      "usage": result["usage"]}, ensure_ascii=False))
    return int(result["status"] not in {"healthy", "handoff_passed", "confirmed", "verified_repair", "clarify_requirement"})
