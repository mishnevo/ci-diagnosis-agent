"""Build the common T8 inputs once. No reference answer is placed in a checkout."""
import hashlib
import json
import tempfile
from pathlib import Path

from ci_agent.action_policy import public
from ci_agent.check_evidence import _read
from ci_agent.incident_graph import IncidentGraph
from ci_agent.investigation import Budget
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import MAX_TEXT, Evidence, Revision
from ci_agent.open_verify import Contract, Verifier

from . import action_java, action_money, graph_pilot, open_pilot, open_transfer
from .compare_replay import scripts

# Case IDs, transfer fixture slots and strategy names are separate namespaces.
CASES = {"01": ("transfer", "a"), "02": ("transfer", "b"), "03": ("transfer", "c"),
         "04": ("archive", None), "05": ("java", None), "06": ("money", None), "07": ("ambiguous", None)}


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def input_digest(folder):
    files = [folder / f"{name}.json" for name in ("baseline", "graph", "contract", "start")]
    files.extend(sorted((folder / "logs").iterdir()))
    if (folder / "inventories").exists():
        files.extend(sorted((folder / "inventories").iterdir()))
    return digest({p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


class _Capture(Verifier):
    def _run(self, workspace, check, budget):
        result = super()._run(workspace, check, budget)
        if "junit" in check and result["state"] != "unavailable":
            data = _read(workspace, check["junit"]["path"], MAX_TEXT)
            (self.logs / (check["name"] + ".xml")).write_bytes(data)
        return result


def _junit_graph(folder, revision, contract, family):
    sources = {}
    for check in contract.checks:
        name = check["name"]
        xml = folder / "logs" / (name + ".xml")
        sources[name] = {"kind": "junit", "name": xml.name, "tests": check["junit"]["tests"],
                         "sha256": hashlib.sha256(xml.read_bytes()).hexdigest()}
    if family == "archive":
        sources["ci/package.toml"] = {"kind": "file", "path": "ci/package.toml", "settings": {"format": "gztar"}}
    scope = {"repository": "local/project", "sha": revision.sha, "run": int(revision.sha[:12], 16) + 1, "attempt": 1}
    write_json(folder / "graph.json", {"version": 1, "scope": scope, "sources": sources, "order": [], "transfers": []})


def prepare(folder, case, *, replay, image=None):
    family, slot = CASES[case]
    try:
        if slot or family == "archive":
            if slot:
                open_transfer.prepare(folder, slot)
                graph_pilot.write_graph(folder)
                requirement = "Consume the exact artifact named by the public project contract."
            else:
                open_pilot.prepare(folder, family, record=replay)
                requirement = "The release must be a gzip-compressed tar archive."
            contract = read_json(folder / "contract.json")
            contract["response"] = {"requirement": requirement}
            write_json(folder / "contract.json", contract)
        elif family == "java":
            action_java.prepare(folder, record=replay)
        else:
            action_money.prepare(folder, ambiguous=family == "ambiguous", record=replay)
        turns = scripts(folder, family) if replay else {}
    finally:
        (folder / "replay.json").unlink(missing_ok=True)
    revision = Revision(folder / "project")
    contract = Contract(folder / "contract.json")
    logs = folder / "logs"
    logs.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        capture = _Capture(revision, contract, Path(work) / "snapshot", image)
        capture.logs = logs
        baseline = capture.run(None, Budget())
    target = next(row for row in baseline["checks"] if row["name"] == contract.target)
    if (any(row["state"] == "unavailable" for row in baseline["checks"])
            or target["state"] != "failed" or not target["matches_failure"]
            or (not slot and target.get("reproduction", {}).get("state") != "passed")):
        raise ValueError(f"{case}: cannot reproduce target {contract.target} in the selected sandbox")
    write_json(folder / "baseline.json", baseline)
    if not slot:
        _junit_graph(folder, revision, contract, family)
    graph = IncidentGraph(read_json(folder / "graph.json"), revision, Evidence(sorted(logs.iterdir())))
    spec = next(row for row in contract.checks if row["name"] == contract.target)
    diff = revision.git("diff", "--no-ext-diff", "--no-textconv", revision.base, revision.sha, "--")
    packet = public({"sha": revision.sha, "symptom": spec["failure"], "log": target["_full_output"][:3500],
                     "diff": diff.decode()[:6000], "requirement": contract.response["requirement"],
                     "locations": list(dict.fromkeys([*graph.sources, *revision.entries])),
                     "stages": [k for k, v in graph.sources.items() if v["kind"] == "log"],
                     "files": list(revision.entries), "operations": graph.operations})
    write_json(folder / "start.json", packet)
    return {"case": case, "family": family, "sha": revision.sha, "start_sha256": digest(packet),
            "inputs_sha256": input_digest(folder), "image": capture.image,
            "replay_sha256": digest(turns) if turns else None}, turns
