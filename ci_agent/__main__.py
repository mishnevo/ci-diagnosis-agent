import argparse
import json
import subprocess
import sys
from pathlib import Path

from .diagnosis import decide
from .github import run_evidence
from . import investigate_cli, open_cli
from .observations import read_json
from .pilot import run_pilot
from .trials import PROFILES, run_trial


def main():
    parser = argparse.ArgumentParser(description="Diagnose and verify CI failures in the supported project profiles.")
    commands = parser.add_subparsers(dest="command", required=True)
    investigate_cli.add_arguments(commands)
    open_cli.add_arguments(commands)
    pilot = commands.add_parser("pilot", help="run the real tests and check a permitted CI repair")
    pilot.add_argument("--project", type=Path, default=Path("demo"))
    pilot.add_argument("--out", type=Path, default=Path("results"))
    trial = commands.add_parser("trial", help="run one supported project and verify an action in a clean copy")
    trial.add_argument("--profile", required=True, choices=PROFILES)
    trial.add_argument("--project", type=Path, required=True)
    trial.add_argument("--out", type=Path, required=True, help="new or empty evidence directory")
    replay = commands.add_parser("diagnose", help="diagnose a saved evidence.json without executing the project")
    replay.add_argument("evidence", type=Path)
    remote = commands.add_parser("github", help="diagnose one GitHub Actions run containing pilot evidence")
    remote.add_argument("run_id", type=int)
    remote.add_argument("--repo", required=True, metavar="OWNER/REPO")
    remote.add_argument("--attempt", type=int)
    remote.add_argument("--case", help="case ID in the development-series artifact")
    args = parser.parse_args()
    try:
        if args.command == "investigate-open":
            return open_cli.execute(args)
        if args.command == "investigate":
            return investigate_cli.execute(args)
        if args.command == "trial":
            result = run_trial(args.profile, args.project, args.out)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return result["original_exit"] or int(result["decision"]["outcome"] != "healthy")
        if args.command == "pilot":
            evidence, decision, _, output = run_pilot(args.project, args.out)
            print((output / "pytest.txt").read_text(encoding="utf-8"))
            print((output / "summary.md").read_text(encoding="utf-8"))
            print(f"Evidence directory: {output}")
            return evidence["execution"]["exit_code"] or (0 if decision["outcome"] == "healthy" else 2)
        if args.command == "diagnose":
            evidence = read_json(args.evidence)
        else:
            evidence = run_evidence(args.repo, args.run_id, args.attempt, args.case)
        print(json.dumps(decide(evidence), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as error:
        print(f"ci_agent: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
