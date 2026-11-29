"""Diagnose a single artifact handoff using independent evidence at its three stages."""

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from examples.transfer.pipeline import filename, inventory, stage
from .investigation import Fact, Probe, Unavailable, hypothesis, investigate
from .observations import read_json, write_json


PROBES = (Probe("produced", 2), Probe("published", 1), Probe("received", 3),
          Probe("requested_expected_name", 0.3), Probe("same_bytes", 1))
HYPOTHESES = (
    hypothesis("not_built", "C1", "producer", {"produced": "no", "published": "no", "received": "no"},
               ("produced", "published")),
    hypothesis("not_published", "C1", "publication", {"produced": "yes", "published": "no", "received": "no"},
               ("produced", "published")),
    hypothesis("stale_name", "C1", "consumer", {"produced": "yes", "published": "yes", "received": "yes",
               "requested_expected_name": "no", "same_bytes": "yes"}, ("published", "received", "requested_expected_name", "same_bytes")),
)
DELIVERY = hypothesis("not_received", "C1", "delivery", {"published": "yes", "received": "no"}, ("published", "received"))
FIELDS = {"producer": "build_name", "publication": "publish_name", "consumer": "consume_name"}


def item_fact(items, expected, ref):
    if not isinstance(items, dict) or any(not isinstance(k, str) or not isinstance(v, str) or
                                         not re.fullmatch(r"[a-f0-9]{64}", v) for k, v in items.items()):
        raise Unavailable("Complete inventory and SHA-256 digests are required")
    return Fact("yes", ref, items[expected]) if expected in items else Fact("no", ref, "complete inventory")


def lookup(key, expected, source):
    if key == "same_bytes":
        a, b = source.item("published"), source.item("received")
        if a.value != "yes" or b.value != "yes":
            return Fact(None, a.source + " + " + b.source, "both files are needed for comparison")
        return Fact("yes" if a.detail == b.detail else "no", a.source + " + " + b.source, "SHA-256")
    if key == "requested_expected_name":
        value, ref = source.consumer()
        return Fact("yes" if value["requested"] == expected else "no", ref, value["requested"])
    return source.item(key)


def diagnose_transfer(source, expected, budget, policy, adviser=None, *, reserve=False):
    def expand(facts):
        if facts.get("published") and facts["published"].value == "yes":
            return [DELIVERY]
        return []

    value, ref = source.consumer()
    context = {**source.origin, "symptom": value["status"], "symptom_source": ref, "artifact": expected,
               "edges": [["producer", "publication"], ["publication", "delivery"], ["delivery", "consumer"]],
               "additional_locations": ["delivery"]}
    if value["status"] != "missing":
        return {"context": context, "status": "healthy" if value["status"] == "passed" else "unsupported_symptom",
                "diagnosis": None, "observations": {}, "trace": []}
    return investigate(context=context, probes=PROBES, initial=HYPOTHESES, budget=budget, policy=policy,
                       read=lambda key: lookup(key, expected, source), expand=expand, adviser=adviser, reserve=reserve)


class LocalTransfer:
    def __init__(self, project, work, attempt):
        self.expected = filename(read_json(project / "contract.json")["artifact"])
        self.records = {op: stage(op, project, work) for op in ("produce", "publish", "receive", "consume")}
        self.origin = {"profile": "artifact-transfer", "inputs_sha256": inputs_digest(project), "attempt": attempt}

    def consumer(self):
        return self.records["consume"], f"attempt/{self.origin['attempt']}/consume"

    def item(self, key):
        op = {"produced": "produce", "published": "publish", "received": "consume"}[key]
        return item_fact(self.records[op]["inventory"], self.expected, f"attempt/{self.origin['attempt']}/{op}")


def inputs_digest(project):
    checksums = inventory(project)
    return hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()


def run_local_transfer(project, budget, policy="adaptive", adviser=None):
    original_config = read_json(project / "ci.json")
    contract = read_json(project / "contract.json")
    expected = filename(contract["artifact"])
    resources = filename(contract["resource"])
    if resources in {"contract.json", "ci.json", "pipeline.py"}:
        raise ValueError("Resource must be independent of the pipeline configuration")
    names = ("ci.json", "contract.json", resources)
    def original_hashes():
        return {name: hashlib.sha256((project / name).read_bytes()).hexdigest() for name in names}
    original_inputs = original_hashes()
    with tempfile.TemporaryDirectory(prefix="ci-handoff-") as tmp:
        root = Path(tmp)
        copied = root / "project"
        copied.mkdir()
        for name in names:
            shutil.copyfile(project / name, copied / name)
        history, applied, seen = [], {}, set()
        config = original_config.copy()
        previous = None
        while True:
            if budget.remaining() <= 0:
                status = "budget_exhausted"
                break
            attempt = len(history) + 1
            before = inventory(copied)
            source = LocalTransfer(copied, root / f"work-{attempt}", attempt)
            after = inventory(copied)
            step = {"origin": source.origin, "stages": source.records}
            history.append(step)
            if previous is not None or source.records["consume"]["status"] == "passed":
                # Reconstruct the expected configuration from the protected original and approved fields.
                checks = {"P": source.records["consume"]["status"] == "passed",
                          "J": tuple(source.records) == ("produce", "publish", "receive", "consume"),
                          "A": all(source.item(q).value == "yes" for q in ("produced", "published", "received"))
                               and len({source.item(q).detail for q in ("produced", "published", "received")}) == 1,
                          "K": before == after and original_hashes() == original_inputs
                               and {k: v for k, v in after.items() if k != "ci.json"} ==
                                   {k: v for k, v in original_inputs.items() if k != "ci.json"}
                               and read_json(copied / "ci.json") == {**original_config, **applied}}
                step["verification"] = {"confirmed": all(checks.values()), "checks": checks}
                if all(checks.values()):
                    status = "verified_repair" if previous is not None else "healthy"
                    break
                if not checks["K"] or source.records["consume"]["status"] == "passed":
                    status = "verification_rejected"
                    break
            if before != after:
                status = "inputs_changed"
                break
            result = diagnose_transfer(source, expected, budget, policy, adviser, reserve=True)
            step["investigation"] = result
            verdict = result["diagnosis"]
            if verdict is None:
                status = result["status"]
                break
            # A model explanation may authorize an edit only with the profile's independent witnesses.
            location = verdict["location"]
            standard = next((h for h in HYPOTHESES if h.location == location), None)
            observed = result["observations"]
            if (not standard or not all(q in observed and observed[q]["value"] in standard.predictions[q]
                                        for q in standard.required)):
                status = "diagnosed_only"
                break
            field = FIELDS[location]
            if verdict["category"] != "C1" or field in seen or config[field] == expected:
                status = "diagnosed_only"
                break
            if budget.reruns >= budget.max_reruns or budget.remaining() <= 0:
                status = "verification_budget_exhausted"
                break
            previous = {"file": "ci.json", "key": field, "old": config[field], "new": expected}
            step["candidate"] = previous
            seen.add(field)
            applied[field] = config[field] = expected
            write_json(copied / "ci.json", config)
            budget.reruns += 1
    return {"profile": "artifact-transfer", "status": status, "rounds": history, "usage": budget.usage()}
