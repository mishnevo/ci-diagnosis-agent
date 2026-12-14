"""Recorded development cases for exercising the comparison protocol without a model.

Build these scripts before launching a strategy. Only the replay transport receives
its own turns. No live strategy should call this fixture builder.
"""
import difflib
import json
from pathlib import Path

from ci_agent.observations import read_json
from ci_agent.open_investigation import Replay
from ci_agent.open_sources import Revision


# Specific lines in these public development fixtures, not a general localisation rule.
_SOURCES = {"archive": ("ci/package.toml", 1, "format"), "java": ("ci.json", 2, "release"),
            "money": ("src/Refund.java", 6, "settle"), "ambiguous": ("src/Refund.java", 6, "settle")}


class ScriptedReplay(Replay):
    """Resolve citation IDs at delivery, irrespective of the selected probe order."""

    def complete(self, messages, max_output, timeout):
        turn, usage = super().complete(messages, max_output, timeout)
        marker = turn.get("evidence")
        if not isinstance(marker, dict) or set(marker) != {"confirmed_and_file_line"}:
            return turn, usage
        payload = json.loads(messages[-1]["content"])
        try:
            incident = payload["incident"]
            basis = incident["confirmed"] if "confirmed" in incident else incident["matched_evidence"]
            citations = [{"id": ref["id"], "line": ref["line"]} for ref in basis["evidence"]]
            source = next(row["id"] for row in reversed(payload["history"])
                          if row.get("tool") == "file" and "probe" not in row and "id" in row)
        except (KeyError, StopIteration, TypeError) as exc:
            raise ValueError("Replay requires confirmed citations and a file inspection") from exc
        if not citations:
            raise ValueError("Replay requires at least one confirmed citation")
        citations.append({"id": source, "line": marker["confirmed_and_file_line"]})
        return {**turn, "evidence": citations}, usage


def _inspect(path):
    return {"kind": "inspect", "tool": "file", "args": {"path": path},
            "hypothesis": "The project sets the failing behaviour here.",
            "expect": "Find the exact line implementing the setting or calculation."}


def _transfer(folder):
    revision = Revision(folder / "project")
    expected = json.loads(revision.file("contract.json"))["artifact"]
    text = revision.file("ci.json").decode()
    config = json.loads(text)
    stages = {"build_name": "produce", "publish_name": "publish", "consume_name": "consume"}
    field, = [name for name in stages if config[name] != expected]
    line, = [n for n, row in enumerate(text.splitlines(), 1) if row.strip().startswith(f'"{field}":')]
    corrected = json.dumps({**config, field: expected}, ensure_ascii=False, indent=2) + "\n"
    patch = "".join(difflib.unified_diff(text.splitlines(True), corrected.splitlines(True),
                                         fromfile="a/ci.json", tofile="b/ci.json"))
    turns = [
        {"kind": "inspect", "tool": "log", "args": {"name": "consume.log"},
         "hypothesis": "The consumer cannot find its input.", "expect": "A missing JAR at consumption."},
        _inspect("ci.json"),
        {"kind": "propose", "location": stages[field],
         "localization": {"stage": stages[field], "file": "ci.json", "symbol": field},
         "cause": f"{field} names {config[field]} instead of the required {expected}.",
         "evidence": [{"id": "E1", "line": 2, "quote": "JAR not found"},
                      {"id": "E2", "line": line, "quote": config[field]}],
         "patch": patch},
    ]
    plans = read_json(Path(__file__).with_name("open_cases") / "transfer_plan.json")
    return turns, plans, "ci.json", line


def _plans(contract, family, path, cause):
    target = contract["target"]
    probes = [{"id": c["name"], "op": "passed", "source": c["name"], "item": c["junit"]["tests"][0]}
              for c in contract["checks"]]
    answers = {p["id"]: "no" if p["id"] == target else "yes" for p in probes}

    def hypothesis(name, explanation, predictions):
        return {"id": name, "cause": explanation, "location": path,
                "predictions": {k: [v] for k, v in predictions.items()}, "required": list(predictions)}

    def plan(operations, *versions):
        return {"kind": "plan", "version": 1, "probes": operations, "hypotheses": list(versions)}

    if family == "archive":
        # The first prediction should be contradicted. The second requires a fresh observation.
        first = plan([p for p in probes if p["id"] == target],
                     hypothesis("h1", "The consumer read the release successfully.", {target: "yes"}))
        setting = {"id": "format", "op": "equals", "source": path, "path": "format", "item": "gztar"}
        return [first, plan([*probes, setting], hypothesis("h2", cause, {**answers, "format": "no"}))]
    versions = [hypothesis("h1", cause, answers)]
    if family in ("money", "ambiguous"):
        versions.append(hypothesis("h2", "Rounding is incorrect for both ties and ordinary amounts.",
                                   dict.fromkeys(answers, "no")))
    return [plan(probes, *versions)]


def scripts(folder: Path, family: str) -> dict[str, list[dict]]:
    """Create independent, JSON-serializable B/C/D transcripts for known open cases."""
    if family == "transfer":
        turns, plans, path, line = _transfer(folder)
    elif family in _SOURCES:
        path, line, symbol = _SOURCES[family]
        turns = read_json(folder / "replay.json")
        for turn in turns:
            if turn["kind"] in ("propose", "clarify"):
                turn["location"] = path
                turn["localization"] = {"file": path, "symbol": symbol}
        plans = _plans(read_json(folder / "contract.json"), family, path, turns[-1]["cause"])
    else:
        raise ValueError("Unknown development case family")

    actions = [turn for turn in turns if turn["kind"] in ("propose", "clarify")]
    first = {k: v for k, v in actions[0].items() if k in ("location", "localization", "cause", "patch", "question")}
    repair = [{**turn, "evidence": {"confirmed_and_file_line": line}} for turn in actions]
    return {"B": [first], "C": turns, "D": [*plans, _inspect(path), *repair]}
