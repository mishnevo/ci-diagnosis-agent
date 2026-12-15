"""Non-interactive baselines. Only the external evaluator executes proposed changes."""
import difflib
import json

from ci_agent.action_policy import public
from ci_agent.graph_sources import _inventory, _json, _Unknown
from ci_agent.investigation import Unavailable
from ci_agent.localization import validate_localization
from ci_agent.open_sources import clean
from ci_agent.transfer import FIELDS, diagnose_transfer, item_fact
from examples.transfer.pipeline import filename


_REQUIRED = ("sha", "symptom", "log", "diff", "requirement", "locations", "operations")
START_FIELDS = (*_REQUIRED, "stages", "files")
STAGES = {"producer": "produce", "publication": "publish", "consumer": "consume", "delivery": "receive"}


def _report(revision, budget, status, reason, *, event=None, proposal=None, trace=None):
    return {"status": status, "reason": reason, "proposal": {"sha": revision.sha, **(proposal or {})},
            "usage": budget.usage(), "events": [event] if event else [], "trace": trace or []}


class _TransferLogs:
    """Adapt the recorded handoff to the legacy rules without re-running the pipeline."""

    def __init__(self, evidence, sha, artifact, config):
        self.origin = {"sha": sha, "profile": "artifact-transfer"}
        self.evidence = evidence
        self.artifact = artifact
        data = evidence.log("consume.log")
        _inventory(data, "consume")
        row, = [line for line in data.decode().splitlines() if line.startswith("CI-TRANSFER consume ")]
        self.record = _json(row.split(" ", 2)[2])
        if (self.record.get("status") != "missing"
                or filename(self.record.get("requested")) != config["consume_name"]):
            raise Unavailable("The consumer did not reproduce a missing artifact on this configuration")

    def consumer(self):
        return self.record, "consume.log"

    def item(self, key):
        stage = {"produced": "produce", "published": "publish", "received": "receive"}[key]
        name = stage + ".log"
        try:
            inventory = _inventory(self.evidence.log(name), stage)
        except (OSError, ValueError, _Unknown) as exc:
            raise Unavailable("Missing or incomplete stage inventory") from exc
        return item_fact(inventory, self.artifact, name)


def rules(revision, evidence, start, budget):
    """A: use fixed-order profile rules on the incident commit and attached stage logs."""
    if start.get("sha") != revision.sha:
        return _report(revision, budget, "invalid_input", "Start packet belongs to another revision")
    if (not {"ci.json", "contract.json"} <= revision.entries.keys()
            or "consume.log" not in evidence.logs):
        return _report(revision, budget, "unsupported", "No recorded artifact-transfer profile")
    try:
        artifact = filename(_json(revision.file("contract.json").decode())["artifact"])
        original = revision.file("ci.json").decode()
        config = _json(original)
        if not isinstance(config, dict) or set(config) != set(FIELDS.values()):
            return _report(revision, budget, "unsupported", "Incompatible transfer settings")
        source = _TransferLogs(evidence, revision.sha, artifact, config)
        result = diagnose_transfer(source, artifact, budget, policy="fixed")
    except (OSError, ValueError, TypeError, KeyError, Unavailable, _Unknown):
        return _report(revision, budget, "insufficient_evidence", "Inconsistent or missing transfer evidence")
    diagnosis = result["diagnosis"]
    if not diagnosis:
        return _report(revision, budget, result["status"], "No confirmed transfer rule", trace=result["trace"])
    role = diagnosis["location"]
    field = FIELDS.get(role)
    if not field or config[field] == artifact:
        return _report(revision, budget, "abstained", "No justified configuration edit",
                       proposal={"location": STAGES[role], "cause": diagnosis["key"]}, trace=result["trace"])
    candidate = json.dumps({**config, field: artifact}, ensure_ascii=False, indent=2) + "\n"
    patch = "".join(difflib.unified_diff(original.splitlines(True), candidate.splitlines(True),
                                         fromfile="a/ci.json", tofile="b/ci.json"))
    proposal = {"location": STAGES[role], "cause": diagnosis["key"], "patch": patch,
                "localization": {"stage": STAGES[role], "file": "ci.json", "symbol": field}}
    return _report(revision, budget, "proposed", "Confirmed transfer rule", proposal=proposal, trace=result["trace"])


def _rejection_code(reply, packet):
    """Return only a fixed category, never model-supplied keys, text or validation errors."""
    if not isinstance(reply, dict):
        return "invalid_schema"
    fields = set(reply)
    if fields != {"reason"}:
        fields.discard("localization")
        if fields not in ({"location", "cause", "patch"}, {"location", "cause", "question"}):
            return "invalid_schema"
        try:
            validate_localization(reply, packet)
        except ValueError:
            return "invalid_localization"
    limits = {"reason": 900, "cause": 900, "location": 512, "patch": 48000, "question": 900}
    for key in fields:
        value = reply[key]
        if (not isinstance(value, str) or not value.strip() or "\0" in value or len(value) > limits[key]
                or any(0xD800 <= ord(ch) <= 0xDFFF for ch in value)
                or clean(value) != value):
            return "invalid_field"
    if "question" in reply:
        question = reply["question"]
        if not question.rstrip().endswith("?") or not any(c.isalnum() for c in question):
            return "invalid_question"
    if "patch" in reply:
        patch = reply["patch"]
        if (len(patch.encode()) > limits["patch"] or not patch.startswith(("--- a/", "diff --git a/"))
                or "\n+++ b/" not in patch or "\n@@ " not in patch):
            return "invalid_patch"
    return None


def oneshot(revision, start, adviser, budget):
    """B: send precisely one public packet. Invalid answers receive no repair turn."""
    if start.get("sha") != revision.sha or not all(k in start for k in _REQUIRED):
        return _report(revision, budget, "invalid_input", "Incomplete packet or wrong revision")
    packet = public({key: value for key, value in start.items() if key in START_FIELDS or key == "workflow"})
    reply, event = adviser.ask("oneshot", packet, budget)
    if event["status"] != "received":
        status = "budget_exhausted" if event["status"] == "budget_exceeded" else event["status"]
        report = _report(revision, budget, status, "No usable one-shot response", event=event)
        if status == "invalid_response":
            report["rejection_code"] = "invalid_completion"
        return report
    code = _rejection_code(reply, packet)
    if code:
        report = _report(revision, budget, "invalid_response", "Invalid one-shot proposal", event=event)
        report["rejection_code"] = code
        return report
    if "patch" in reply:
        reply = {**reply, "patch": reply["patch"].rstrip("\n") + "\n"}
    status = "abstained" if "reason" in reply else "clarification" if "question" in reply else "proposed"
    return _report(revision, budget, status, reply.get("reason", ""), event=event, proposal=reply)
