"""Recover observed workflow edges from a pinned file and attempt-bound evidence."""

import re
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter

import yaml

from .open_sources import MAX_BLOB, MAX_TEXT, clean, relative


class _WorkflowLoader(yaml.BaseLoader):
    """Keep scalar IDs such as 'on' as strings. Never construct objects or expand aliases."""

    def compose_node(self, parent, index):
        event = self.peek_event()
        if isinstance(event, yaml.AliasEvent) or event.tag is not None:
            raise ValueError("Workflow aliases and explicit YAML tags are unsupported")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node)
            if not isinstance(key, str) or key == "<<" or key in result:
                raise ValueError("Expected distinct workflow keys without YAML merges")
            result[key] = self.construct_object(value_node)
        return result


def _workflow(text):
    if not isinstance(text, str) or len(text.encode()) > MAX_TEXT:
        raise ValueError("Missing or oversized workflow")
    try:
        doc = yaml.load(text, Loader=_WorkflowLoader)
    except (yaml.YAMLError, RecursionError):
        raise ValueError("Invalid workflow YAML") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("jobs"), dict):
        raise ValueError("Expected workflow jobs")
    return doc["jobs"]


def _actions(spec):
    steps = spec.get("steps", [])
    if not isinstance(steps, list):
        raise ValueError("Expected workflow steps")
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("uses", ""), str):
            raise ValueError("Invalid workflow step")
        match = re.fullmatch(r"actions/(upload|download)-artifact@[^\s]+", step.get("uses", ""), re.I)
        if not match:
            continue
        options = step.get("with", {})
        if not isinstance(options, dict) or len({k.lower() for k in options}) != len(options):
            raise ValueError("Expected an object for artifact action inputs")
        options = {k.lower(): v for k, v in options.items()}
        name = options.get("name")
        dynamic = (not isinstance(name, str) or not name.strip() or "${{" in name or not name.isprintable()
                   or len(name) > 256 or name != clean(name))
        foreign = {"run-id", "repository", "pattern", "artifact-ids"}.intersection(options)
        yield match[1].lower(), None if dynamic or foreign else name


# Check the action's success messages. An input echo, a download plan or a URL alone is insufficient.
_JOB = re.compile(r"[a-zA-Z_][a-zA-Z0-9_-]{0,95}")
_PREFIX = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z\s+")
_GROUP = re.compile(r"##\[group\]Run actions/(upload|download)-artifact@[^\s]+", re.I)
_UPLOAD = re.compile(r"Artifact (.{1,256}) (?:successfully finalized\. Artifact ID |"
                     r"has been successfully uploaded! Final size is \d+ bytes\. Artifact ID is )([1-9][0-9]{0,19})")
_DOWNLOAD = re.compile(r"- (.{1,256}) \(ID: ([1-9][0-9]{0,19})(?:, Size: [^\n]*)?\)")


def _records(log):
    if not isinstance(log, str) or len(log.encode()) > MAX_BLOB or "\x00" in log:
        raise ValueError("Expected a bounded job log")
    uploads, downloads = {}, {}
    # Full runner logs label steps. An excerpt without runner groups must still
    # supply a complete action receipt. Never join a plan and a later step's success.
    grouped = "##[group]" in log
    action = pending = header = None
    for number, line in enumerate(log.splitlines(), 1):
        message = _PREFIX.sub("", line).strip()
        if message.startswith(("##[group]", "##[error]", "##[warning]", "Post job cleanup.")):
            step = _GROUP.fullmatch(message)
            action = step[1].lower() if step else None
            pending = header = None
            continue
        if not grouped or action == "upload":
            if match := _UPLOAD.fullmatch(message):
                uploads[(match[1], int(match[2]))] = number
        if grouped and action != "download":
            continue
        if message == "Preparing to download the following artifacts:":
            header, pending = number, None
        elif (message.startswith(("Downloading single artifact", "Downloading multiple artifacts"))
              or "digest mismatch" in message.lower() or "truncated" in message.lower()):
            pending = header = None
        elif match := _DOWNLOAD.fullmatch(message):
            # A multiple-archive listing cannot establish which item a particular
            # completion refers to, even if the first row matches the expected ID.
            identity = (match[1], int(match[2]))
            pending = (identity, number) if header == number - 1 else None
        # A per-file completion can precede a digest warning or a failed action.
        elif message == "Download artifact has finished successfully":
            if pending:
                key, start = pending
                downloads[key] = (start, number)
            pending = header = None
    return uploads, downloads


def upload_line(log: str, name: str, artifact_id: int) -> int | None:
    """Return a one-based success line for this exact archive, if present."""
    return _records(log)[0].get((name, artifact_id))


def _link(child, name, producers, jobs, artifacts, records):
    parent = next(iter(producers)) if len(producers) == 1 else None
    archive = artifacts.get(name)
    refs = {"consumer_job": jobs[child]["id"]}
    link = {"from": parent, "to": child, "artifact": name, "sources": refs, "state": "unconfirmed"}
    if parent:
        refs["producer_job"] = jobs[parent]["id"]
    if archive:
        refs["artifact_id"] = archive["id"]
    if name is None:
        link["reason"] = "Unresolved artifact name or download scope"
    elif not parent or parent == child:
        link["reason"] = "No unique captured producer"
    elif not archive or not archive["items"] or archive["job"] != parent:
        link["reason"] = "Missing verified archive for this producer"
    else:
        identity = (name, archive["id"])
        upload = records[parent][0].get(identity)
        download = records[child][1].get(identity)
        if upload:
            refs["upload_line"] = upload
        if download:
            refs["download_line"], refs["completion_line"] = download
        if upload and download:
            link.update(state="confirmed", reason="Both jobs report this verified archive ID and name")
        else:
            link["reason"] = "Missing upload or completed download evidence for this archive"
    return link


def workflow_graph(text: str, jobs: dict[str, dict], artifacts: dict[str, dict]) -> dict:
    """Infer order among captured job IDs and separately document artifact handoffs.

    The caller binds logs and verified ZIP inventories to a single attempt. A confirmed
    link means that the archive was downloaded. File contents at the destination still
    need separate observation by IncidentGraph. Dynamic selectors are never evaluated.
    """
    specs = _workflow(text)
    order, producers, consumers, records = [], defaultdict(set), [], {}
    for inputs in (jobs, artifacts):
        if not isinstance(inputs, dict):
            raise ValueError("Expected evidence maps")
        ids = set()
        for label, row in inputs.items():
            if (not isinstance(label, str) or not label.strip() or len(label) > 256 or not label.isprintable()
                    or clean(label) != label or not isinstance(row, dict) or type(row.get("id")) is not int
                    or not 0 < row["id"] < 10**20 or row["id"] in ids):
                raise ValueError("Expected distinct positive evidence IDs")
            ids.add(row["id"])
    for archive in artifacts.values():
        if (not isinstance(archive.get("job"), str) or not _JOB.fullmatch(archive["job"])
                or not isinstance(archive.get("items"), list)):
            raise ValueError("Missing archive provenance or inventory")
        for item in archive["items"]:
            relative(item)
            if not item.isprintable() or clean(item) != item:
                raise ValueError("Invalid archive item name")
        if len(archive["items"]) != len(set(archive["items"])):
            raise ValueError("Duplicate archive items")
    for job, row in jobs.items():
        spec = specs.get(job)
        if not isinstance(spec, dict) or not _JOB.fullmatch(job) or "log" not in row:
            raise ValueError("Expected a captured workflow job ID and log")
        needs = spec.get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        if (not isinstance(needs, list) or not all(isinstance(n, str) and _JOB.fullmatch(n) for n in needs)
                or len(needs) != len(set(needs))):
            raise ValueError("Invalid needs declaration")
        order.extend([parent, job] for parent in needs if parent in jobs)
        records[job] = _records(row["log"])
        for action, name in _actions(spec):
            if action == "upload" and name is not None:
                producers[name].add(job)
            elif action == "download":
                consumers.append((job, name))
    links, transfers = [], {}
    for child, name in consumers:
        link = _link(child, name, producers[name], jobs, artifacts, records)
        links.append(link)
        if link["state"] == "confirmed":
            for item in artifacts[name]["items"]:
                transfers[link["from"], child, item] = None
    topology = TopologicalSorter()
    for parent, child, *_ in [*order, *transfers]:
        topology.add(child, parent)
    try:
        topology.prepare()
    except CycleError as exc:
        raise ValueError("Cyclic workflow graph") from exc
    return {"order": order, "transfers": [list(edge) for edge in transfers], "links": links}
