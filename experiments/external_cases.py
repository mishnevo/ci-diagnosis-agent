"""Import development incidents. Only operator-owned contracts can provide check commands."""
import hashlib
import json
import re
import tempfile
import zlib
from pathlib import Path
from zipfile import BadZipFile

from ci_agent.action_policy import public
from ci_agent.check_evidence import _read
from ci_agent.graph_sources import _Unknown, _archive
from ci_agent.incident_graph import IncidentGraph
from ci_agent.investigation import Budget
from ci_agent.observations import write_json
from ci_agent.open_sources import MAX_BLOB, MAX_TEXT, Evidence, Revision, clean, excerpt, relative
from ci_agent.open_verify import Contract, _unique
from ci_agent.workflow_graph import upload_line, workflow_graph
from .compare_cases import _Capture, digest, input_digest
from .open_transfer import _git


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _load(path):
    try:
        return json.loads(_read(path.parent, path.name, MAX_TEXT), object_pairs_hook=_unique)
    except (ValueError, RecursionError, TypeError, OSError):
        raise ValueError("Invalid or unavailable operator file") from None


def _scope(value):
    if (not isinstance(value, dict) or set(value) != {"repository", "sha", "run", "attempt"}
            or any(type(value[k]) is not int or value[k] < 1 for k in ("run", "attempt"))
            or not isinstance(value["repository"], str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*", value["repository"])
            or not isinstance(value["sha"], str) or not re.fullmatch("[0-9a-f]{40}", value["sha"])):
        raise ValueError("Expected repository, exact commit, run and attempt")
    return value


def descriptors(paths):
    cases = {}
    required = {"version", "case", "family", "project", "scope", "workflow", "job", "symptom", "contract", "evidence"}
    for path in paths:
        data = _load(path)
        if (not isinstance(data, dict) or not required <= data.keys()
                or data.keys() - required - {"replay", "graph"} or type(data["version"]) is not int
                or data["version"] != 1 or any(not isinstance(v, str) or not v.strip() or not v.isprintable()
                                               for k, v in data.items() if k not in ("scope", "version"))
                or any(not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,63}", data[k]) for k in ("case", "family"))
                or data["case"] in cases or not re.fullmatch("[A-Za-z_][A-Za-z0-9_-]{0,95}", data["job"])
                or not re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", relative(data["workflow"]))
                or clean(data["symptom"]) != data["symptom"] or len(data["symptom"]) > 256):
            raise ValueError("Invalid or duplicate external case descriptor")
        _scope(data["scope"])
        for name in ("contract", "project", "evidence", "replay", "graph"):
            if name in data:
                data[name] = path.absolute().parent / data[name]
        cases[data["case"]] = data
    return cases


def _freeze(project, dest, sha):
    # Make the incident and its first diff available, never the source checkout,
    # its other refs, working tree or a later fixing revision.
    if not project.is_dir():
        raise ValueError("Missing local Git checkout")
    dest.mkdir()
    _git(dest, "init", "-q", "-b", "incident")
    _git(dest, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules", "--depth=2", "--",
         str(project.resolve()), sha)
    _git(dest, "update-ref", "refs/heads/incident", "FETCH_HEAD")
    revision = Revision(dest)
    if revision.sha != sha:
        raise ValueError("Wrong Git revision")
    return revision


def _attachments(path, scope, workflow):
    bundle = _load(path)
    if (not isinstance(bundle, dict) or set(bundle) != {"version", "scope", "jobs", "artifacts", "workflow"}
            or bundle["workflow"] != workflow
            or type(bundle["version"]) is not int or bundle["version"] != 1 or _scope(bundle["scope"]) != scope
            or not isinstance(bundle["jobs"], dict) or not isinstance(bundle["artifacts"], dict)
            or not 1 <= len(bundle["jobs"]) + len(bundle["artifacts"]) <= 64):
        raise ValueError("Invalid evidence manifest or different incident")
    total = 0

    def read(record, kind):
        nonlocal total
        fields = {"id", "scope", "path", "sha256"} | ({"job"} if kind == "artifacts" else {"conclusion"})
        ext = "zip" if kind == "artifacts" else "log"
        if (not isinstance(record, dict) or set(record) != fields or _scope(record["scope"]) != scope
                or type(record["id"]) is not int or record["id"] < 1
                or record["path"] != f'{kind}/{record["id"]}.{ext}'):
            raise ValueError("Incorrect evidence binding")
        data = _read(path.parent, record["path"], MAX_BLOB)
        total += len(data)
        if not data or total > 4 * MAX_BLOB or _sha(data) != record["sha256"]:
            raise ValueError("Missing, oversized or modified evidence")
        return data

    jobs, archives = {}, {}
    for key, record in bundle["jobs"].items():
        if not re.fullmatch("[A-Za-z_][A-Za-z0-9_-]{0,95}", key):
            raise ValueError("Invalid job identifier")
        text = clean(read(record, "jobs").decode("utf-8-sig"))
        if not text.strip() or "\0" in text or record["conclusion"] not in ("failure", "success"):
            raise ValueError("Invalid job log")
        jobs[key] = {"id": record["id"], "log": text, "conclusion": record["conclusion"]}
    for name, record in bundle["artifacts"].items():
        data = read(record, "artifacts")
        producer = record["job"]
        if (not isinstance(producer, str) or producer not in jobs or not name or len(name) > 256
                or not name.isprintable() or clean(name) != name
                or not upload_line(jobs[producer]["log"], name, record["id"])):
            raise ValueError("Archive has no matching producer receipt")
        try:
            inventory = _archive(data)
        except (ValueError, BadZipFile, _Unknown, RuntimeError, EOFError, zlib.error):
            raise ValueError("Invalid archive") from None
        if any(not item.isprintable() or clean(item) != item for item in inventory):
            raise ValueError("Non-public artifact member name")
        archives[name] = {"id": record["id"], "job": producer, "items": sorted(inventory),
                          "inventory": inventory, "sha256": record["sha256"]}
    for collection in (jobs, archives):
        if len({v["id"] for v in collection.values()}) != len(collection):
            raise ValueError("Duplicate captured identifier")
    return jobs, archives, digest(bundle)


def _graph(folder, spec, revision, jobs, archives, contract):
    workflow = revision.file(spec["workflow"]).decode("utf-8-sig")
    if "graph" in spec:
        # Manual edges do not depend on support for workflow syntax such as aliases.
        auto = {"order": [], "transfers": [], "links": []}
    else:
        auto = workflow_graph(workflow, jobs, archives)
    sources, logs = {}, folder / "logs"
    for job, info in jobs.items():
        name = job + ".log"
        data = info["log"].encode()
        (logs / name).write_bytes(data)
        sources[job] = {"kind": "log", "name": name, "stage": job, "sha256": _sha(data)}
    sources[spec["job"]]["signals"] = [spec["symptom"]]

    def attach(key, source):
        if key in sources:
            raise ValueError("Ambiguous external graph source ID")
        sources[key] = source

    for check in contract.checks:
        if "junit" in check:
            name = check["name"] + ".xml"
            xml = logs / name
            xml.write_bytes(clean(xml.read_text(encoding="utf-8-sig")).encode())
            attach("junit_" + check["name"], {"kind": "junit", "name": name, "tests": check["junit"]["tests"],
                                             "sha256": _sha((logs / name).read_bytes())})
    # Keep every validated member in the inventory. Bound the interactive probe
    # catalogue separately (one per member, up to three per job-to-job transfer).
    available = 127 - sum(len(s.get("tests", [])) for s in sources.values())
    if available < 0:
        raise ValueError("Too many JUnit probes")
    # Leave room for inspection and a proposal when the same catalogue
    # accompanies multiple turns of a short pilot.
    available = min(available, 32)
    total_edges = len(auto["transfers"])
    auto["transfers"] = auto["transfers"][:available // 4]
    available -= 3 * len(auto["transfers"])
    if archives:
        (folder / "inventories").mkdir()
    for entry in archives.values():
        key = "archive_" + str(entry["id"])
        target = folder / "inventories" / (key + ".json")
        write_json(target, entry["inventory"])
        members = entry["items"][:available]
        available -= len(members)
        attach(key, {"kind": "artifact", "name": target.name, "items": members,
                     "sha256": _sha(target.read_bytes())})

    graph = {"version": 1, "scope": spec["scope"], "sources": sources, "order": auto["order"],
             "transfers": auto["transfers"]}
    if "graph" in spec:
        # Manual graph v1 can add settings or change edges. It cannot replace a captured source.
        manual = _load(spec["graph"])
        if (not isinstance(manual, dict) or _scope(manual.get("scope")) != spec["scope"]
                or not isinstance(manual.get("sources"), dict)):
            raise ValueError("Invalid manual graph or revision")
        for key, source in manual["sources"].items():
            if key in sources:
                if source != sources[key]:
                    raise ValueError("Manual source conflicts with captured evidence")
            elif isinstance(source, dict) and source.get("kind") == "file":
                attach(key, source)
            else:
                raise ValueError("Unbound manual source")
        graph = {**manual, "sources": sources}
        auto["links"] = [{"from": a, "to": b, "item": item, "state": "unconfirmed",
                          "reason": "Declared in the manual graph"} for a, b, item in graph["transfers"]]
    meta = {"path": spec["workflow"], "target": spec["job"], "mode": "manual" if "graph" in spec else "inferred",
            "jobs": {k: v["id"] for k, v in jobs.items()}, "order": graph["order"], "links": auto["links"],
            "omitted_transfer_probes": total_edges - len(auto["transfers"]),
            "archives": {k: {"id": v["id"], "job": v["job"], "sha256": v["sha256"], "members": len(v["items"]),
                             "catalogued": len(sources["archive_" + str(v["id"])]["items"])}
                         for k, v in archives.items()}}
    bound = IncidentGraph(graph, revision, evidence(folder))
    write_json(folder / "graph.json", graph)
    return bound, meta


def evidence(folder):
    archive_dir = folder / "inventories"
    return Evidence(sorted((folder / "logs").iterdir()),
                    inventories=sorted(archive_dir.iterdir()) if archive_dir.exists() else ())


def prepare(folder, spec, *, replay, image=None):
    scope, key = spec["scope"], spec["case"]
    jobs, archives, evidence_hash = _attachments(spec["evidence"], scope, spec["workflow"])
    target_job = jobs.get(spec["job"])
    if not target_job or target_job["conclusion"] != "failure" or spec["symptom"] not in target_job["log"]:
        raise ValueError("The selected job did not report this symptom")
    folder.mkdir(parents=True, mode=0o700)
    revision = _freeze(spec["project"], folder / "project", scope["sha"])
    # The operator's contract stays outside the checkout. Never read a workflow command as a verifier.
    write_json(folder / "contract.json", _load(spec["contract"]))
    contract = Contract(folder / "contract.json")
    if (not contract.response or any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", c["name"]) for c in contract.checks)):
        raise ValueError("External verification requires a public requirement and simple check IDs")
    logs = folder / "logs"
    logs.mkdir()
    with tempfile.TemporaryDirectory() as work:
        capture = _Capture(revision, contract, Path(work) / "snapshot", image)
        capture.logs = logs
        baseline = capture.run(None, Budget())
    target = next(row for row in baseline["checks"] if row["name"] == contract.target)
    if (any(row["state"] == "unavailable" for row in baseline["checks"])
            or target["state"] != "failed" or not target["matches_failure"]
            or target.get("reproduction", {"state": "passed"})["state"] != "passed"):
        raise ValueError("Public verification did not reproduce the target failure")
    write_json(folder / "baseline.json", public(baseline))
    graph, workflow = _graph(folder, spec, revision, jobs, archives, contract)
    diff = (revision.git("diff", "--no-ext-diff", "--no-textconv", revision.base, revision.sha, "--")
            if revision.base else b"")
    paths = list(revision.entries)
    if any(p != clean(p) for p in paths):
        raise ValueError("Non-public project path")
    packet = public({"sha": revision.sha, "symptom": spec["symptom"],
                     "log": excerpt(target_job["log"], find=spec["symptom"]),
                     "diff": diff[:3000].decode(errors="replace"), "workflow": workflow,
                     "requirement": contract.response["requirement"],
                     "locations": list(dict.fromkeys([*graph.sources, *paths])),
                     "stages": list(jobs), "files": paths, "operations": graph.operations})
    write_json(folder / "start.json", packet)
    turns = _load(spec["replay"]) if replay and "replay" in spec else {}
    if replay and (not isinstance(turns, dict) or not set(turns) <= set("BCD")):
        raise ValueError("Expected per-mode Replay responses")
    return {"case": key, "family": spec["family"], "sha": revision.sha, "scope": scope, "external": True,
            "evidence_sha256": evidence_hash, "start_sha256": digest(packet),
            "inputs_sha256": input_digest(folder), "image": capture.image,
            "replay_sha256": digest(turns) if turns else None}, turns
