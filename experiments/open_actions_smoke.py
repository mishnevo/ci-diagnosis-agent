"""Read ordinary logs and an artifact inventory from the completed pilot job in this run."""
import os
import sys
import time
from pathlib import Path

from ci_agent.actions_transfer import ActionsAPI
from ci_agent.adviser import Adviser
from ci_agent.investigation import Budget, Unavailable
from ci_agent.observations import write_json
from ci_agent.open_investigation import Replay, investigate
from ci_agent.open_sources import Revision, RunEvidence


def sample():
    budget = Budget(max_tokens=90000, max_model_calls=8)
    repo, run, attempt = os.environ["GITHUB_REPOSITORY"], int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"])
    revision = Revision(".", os.environ["GITHUB_SHA"])
    source = RunEvidence(ActionsAPI(repo, budget), repo, run, attempt, revision.sha)
    job = next((k for k, j in source.jobs.items() if j.get("name") == "Limit service and diagnosis"), None)
    artifact = next((s.split(" ", 1)[0] for s in source.names() if s.endswith(f" ci-evidence-{run}-{attempt}")), None)
    if not job or not artifact:
        raise Unavailable("Completed job or pilot archive is not available yet")
    queries = [("log", {"name": job, "find": " passed in "}), ("artifacts", {}),
               ("artifact", {"name": artifact, "find": "evidence.json"})]
    turns = [{"kind": "inspect", "tool": tool, "args": args, "hypothesis": "The completed job produced evidence.",
              "expect": "Find the original output in this specific attempt."} for tool, args in queries]
    turns.append({"kind": "stop", "reason": "The inspected job passed. No failure to diagnose."})
    result = investigate(revision, source, Adviser(Replay(turns)), budget)
    seen = result["observations"]
    return result, (len(seen) == 3 and " passed in " in seen["E1"]["text"] and "evidence.json" in seen["E3"]["text"])


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    for retry in range(4):
        try:
            report, ok = sample()
        except Unavailable as e:
            report, ok = {"reason": str(e)}, False
        if ok or retry == 3:
            break
        time.sleep(4)
    write_json(destination, report)
    print("Native GitHub job log and artifact inventory:", "OK" if ok else report.get("reason", "unavailable"))
    raise SystemExit(int(not ok))
