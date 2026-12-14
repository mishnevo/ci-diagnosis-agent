"""CLI for a model-directed investigation of one Git revision."""
import json
import tempfile
from pathlib import Path

from .actions_transfer import ActionsAPI
from .adviser import Adviser, ChatCompletions
from .incident_graph import IncidentGraph
from .investigation import Budget, Unavailable
from .observations import read_json, write_json
from .open_investigation import Replay, investigate
from .open_sources import Evidence, Revision, RunEvidence
from .open_verify import Contract, Verifier
from .selection import GRAPH_POLICIES


def add_arguments(commands):
    p = commands.add_parser("investigate-open", help="investigate CI with general evidence tools and an optional verifier")
    p.add_argument("--project", type=Path, required=True, help="root of a local Git checkout")
    p.add_argument("--policy", choices=("model", *GRAPH_POLICIES), default="model",
                   help="model selects tools (default), or rank predictions on an incident graph. "
                        "Experimental reserve prioritizes direct evidence on the last read")
    p.add_argument("--graph", type=Path, help="operator-owned JSON graph for adaptive, fixed or reserve investigation")
    p.add_argument("--revision", default="HEAD", help="incident commit in that checkout")
    p.add_argument("--base", help="ancestor for comparison; defaults to the incident's first parent")
    p.add_argument("--symptom", default="", help="initial symptom or failed step")
    p.add_argument("--log", type=Path, action="append", default=[], help="attached text log or test report; repeatable")
    p.add_argument("--artifact", type=Path, action="append", default=[], help="attached ZIP; repeatable")
    p.add_argument("--repo", help="GitHub OWNER/REPO for --run")
    p.add_argument("--run", type=int, help="read ordinary GitHub Actions jobs and archives for this revision")
    p.add_argument("--attempt", type=int)
    p.add_argument("--contract", type=Path, help="operator-owned JSON specifying editable paths and independent checks")
    p.add_argument("--image", help="locally available Docker toolchain image for the verifier; default uses bubblewrap")
    provider = p.add_mutually_exclusive_group()
    provider.add_argument("--replay", type=Path, help="ordered JSON responses from a test provider; no API key")
    provider.add_argument("--provider", choices=["chat-completions"], help="live provider (default unless --replay)")
    p.add_argument("--max-model-calls", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=120000)
    p.add_argument("--max-probes", type=int, default=14)
    p.add_argument("--max-api-calls", type=int, default=30)
    p.add_argument("--max-reruns", type=int, default=2, help="candidate attempts, in addition to the original")
    p.add_argument("--max-retries", type=int, choices=(0, 1), default=1,
                   help="retry limit for the unchanged revision, subject to project permission and evidence")
    p.add_argument("--seconds", type=float, default=240)
    p.add_argument("--out", type=Path, help="new directory for the report and verified diff")


def execute(args, *, verifier_type=Verifier):
    if (args.graph is None) != (args.policy == "model"):
        raise ValueError("--graph is required only with --policy adaptive, fixed or reserve")
    if bool(args.repo) != (args.run is not None) or (args.attempt is not None and args.run is None):
        raise ValueError("--run and --repo belong together; --attempt selects a run attempt")
    if args.run is not None and (args.log or args.artifact):
        raise ValueError("Choose GitHub evidence or explicitly attached local evidence")
    if not (args.run is not None or args.log or args.artifact or args.contract or args.graph):
        raise ValueError("Supply a CI run, a log, an artifact or a reproducible check contract")
    if args.image and not args.contract:
        raise ValueError("--image selects a verification toolchain and requires --contract")
    revision = Revision(args.project, args.revision, args.base)
    budget = Budget(seconds=args.seconds, max_model_calls=args.max_model_calls, max_tokens=args.max_tokens,
                    max_api_calls=args.max_api_calls, max_probes=args.max_probes, max_reruns=args.max_reruns,
                    max_retries=args.max_retries)
    provider = Replay(read_json(args.replay)) if args.replay else ChatCompletions.configured()
    contract = Contract(args.contract) if args.contract else None
    if args.out:
        out = args.out
        out.mkdir(parents=True)
    else:
        parent = Path("results")
        parent.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="open-", dir=parent))
    try:
        source = (RunEvidence(ActionsAPI(args.repo, budget), args.repo, args.run, args.attempt, revision.sha)
                  if args.run is not None else Evidence(args.log, args.artifact))
        graph = IncidentGraph(read_json(args.graph), revision, source) if args.graph else None
        with tempfile.TemporaryDirectory(prefix="ci-open-original-") as tmp:
            verifier = verifier_type(revision, contract, Path(tmp), args.image) if contract else None
            result = investigate(revision, source, Adviser(provider), budget, verifier, args.symptom,
                                 policy=args.policy, graph=graph)
    except Unavailable as e:
        status = "budget_exhausted" if "budget exhausted" in str(e) else "insufficient_evidence"
        result = {"mode": "open", "status": status, "context": {"sha": revision.sha, "run": args.run},
                  "reason": str(e), "usage": budget.usage()}
        if args.graph:
            result["policy"] = args.policy
    result["provider"] = "replay" if args.replay else "chat-completions"
    result["limits"] = {k: getattr(budget, k) for k in ("max_model_calls", "max_tokens", "max_probes",
                                                        "max_api_calls", "max_reruns", "max_retries", "seconds")}
    if result["status"] == "verified_repair":
        (out / "verified.patch").write_text(result["attempts"][-1]["patch"], encoding="utf-8")
    write_json(out / "investigation.json", result)
    summary = {"status": result["status"], "diagnosis": result.get("diagnosis"), "reason": result.get("reason"),
               "report": str((out / "investigation.json").resolve())}
    if result.get("compound"):
        summary["findings"] = result["findings"]
    for key in ("recommendation", "question", "clarification", "actions"):
        if key in result:
            summary[key] = result[key]
    print(json.dumps(summary, ensure_ascii=False))
    return int(result["status"] not in {"verified_repair", "diagnosis_only", "retry_succeeded", "recommendation"})
