import json
import subprocess

import pytest

from ci_agent.observations import read_json
from ci_agent.open_investigation import supported
from ci_agent.open_plan import parse_plan
from ci_agent.open_sources import Evidence, Revision, observe
from experiments import action_java, action_money, graph_pilot, open_pilot, open_transfer
from experiments.compare_replay import ScriptedReplay, scripts


def _check_transcripts(bundle, location, path, line):
    assert json.loads(json.dumps(bundle)) == bundle and set(bundle) == {"B", "C", "D"}
    actions = [row for row in bundle["C"] if row["kind"] in {"propose", "clarify"}]
    assert all(row["location"] == location for row in actions)
    expected = {k: v for k, v in actions[0].items() if k not in {"kind", "evidence"}}
    assert bundle["B"] == [expected]
    for mode in ("B", "C"):
        replay = ScriptedReplay(bundle[mode])
        for reply in bundle[mode]:
            assert replay.complete([], 1000, 5) == (reply, None)

    plans = [row for row in bundle["D"] if row["kind"] == "plan"]
    replay = ScriptedReplay(bundle["D"])
    for plan in plans:
        assert replay.complete([], 1000, 5) == (plan, None)
    inspect, _ = replay.complete([], 1000, 5)
    assert inspect["kind"] == "inspect" and inspect["tool"] == "file" and inspect["args"] == {"path": path}
    # IDs come from the observations, not the probe order. Quotes and feedback are not part of the reply.
    refs = [{"id": "E8", "line": 1}, {"id": "E3", "line": 1}]
    payload = {"incident": {"confirmed": {"evidence": [{**r, "quote": "private text"} for r in refs]}},
               "history": [{"tool": "file", "id": "E6"}, {"tool": "file", "id": "E9"},
                           {"tool": "file", "probe": "format", "id": "E10"}, {"feedback": "private text"}]}
    messages = [{"role": "user", "content": json.dumps(payload)}]
    for row in actions:
        expected = {**row, "evidence": [*refs, {"id": "E9", "line": line}]}
        assert replay.complete(messages, 1000, 5) == (expected, None)
    with pytest.raises(ValueError, match="Replay ended"):
        replay.complete(messages, 1000, 5)
    return plans


@pytest.mark.parametrize("slot,stage,line", [("a", "produce", 2), ("b", "publish", 3), ("c", "consume", 4)])
def test_transfer_uses_current_public_files_and_cites_the_changed_field(tmp_path, slot, stage, line):
    open_transfer.prepare(tmp_path, slot)
    revision = Revision(tmp_path / "project")
    (revision.root / "ci.json").write_text("dirty working tree")
    bundle = scripts(tmp_path, "transfer")
    plans = _check_transcripts(bundle, stage, "ci.json", line)
    assert plans == read_json(graph_pilot.REPLAY)
    evidence = Evidence((tmp_path / "logs").glob("*.log"))
    observations = {f"E{i}": {**turn, "text": observe(revision, evidence, turn["tool"], turn["args"])}
                    for i, turn in enumerate(bundle["C"][:-1], 1)}
    finding = supported(bundle["C"][-1], observations)
    assert finding["evidence"][-1]["line"] == line
    copy = tmp_path / "copy"
    revision.snapshot(copy)
    subprocess.run(["git", "apply", "--no-index", "-"], cwd=copy, input=bundle["B"][0]["patch"],
                   text=True, timeout=10, check=True)
    assert set(read_json(copy / "ci.json").values()) == {read_json(copy / "contract.json")["artifact"]}


@pytest.mark.parametrize("family,path,line", [
    ("archive", "ci/package.toml", 1), ("java", "ci.json", 2),
    ("money", "src/Refund.java", 6), ("ambiguous", "src/Refund.java", 6),
])
def test_recorded_actions_and_plans_use_the_public_junit_checks(tmp_path, family, path, line):
    if family == "archive":
        open_pilot.prepare(tmp_path, family)
    elif family == "java":
        action_java.prepare(tmp_path)
    else:
        action_money.prepare(tmp_path, ambiguous=family == "ambiguous")
    bundle = scripts(tmp_path, family)
    plans = _check_transcripts(bundle, path, path, line)
    symbol = {"archive": "format", "java": "release"}.get(family, "settle")
    assert bundle["B"][0]["localization"] == {"file": path, "symbol": symbol}
    original = [{k: v for k, v in turn.items() if k not in ("location", "localization")} for turn in bundle["C"]]
    assert original == read_json(tmp_path / "replay.json")
    contract = read_json(tmp_path / "contract.json")
    checks = {c["name"]: {"op": "passed", "source": c["name"], "item": c["junit"]["tests"][0]}
              for c in contract["checks"]}
    predicted = {name: ("no",) if name == contract["target"] else ("yes",) for name in checks}
    if family == "archive":
        assert len(plans) == 2
        wrong = parse_plan(plans[0], operations=checks, locations=[path]).hypotheses[0]
        assert wrong.predictions == {"consumer": ("yes",)}
        checks["format"] = {"op": "equals", "source": path, "path": "format", "item": "gztar"}
        predicted["format"] = ("no",)
    else:
        assert len(plans) == 1
    versions = parse_plan(plans[-1], operations=checks, locations=[path]).hypotheses
    assert versions[0].predictions == predicted
    assert all(set(h.required) == set(checks) for h in versions)
    if family in ("money", "ambiguous"):
        assert len(versions) == 2 and versions[1].predictions == {"ties": ("no",), "normal": ("no",)}
        assert ("question" in bundle["B"][0]) == (family == "ambiguous")
    if family == "java":
        assert '+  "release": 17' in bundle["B"][0]["patch"]
        assert '+  "release": 21' in bundle["D"][-1]["patch"]


def test_replay_never_invents_missing_references(tmp_path):
    action_java.prepare(tmp_path)
    turn = scripts(tmp_path, "java")["D"][-1]
    for refs, history in [([], [{"id": "E3", "tool": "file"}]),
                          ([{"id": "E1", "line": 1}], [{"id": "E2", "tool": "file", "probe": "setting"}])]:
        payload = {"incident": {"confirmed": {"evidence": refs}}, "history": history}
        with pytest.raises(ValueError, match="Replay requires"):
            ScriptedReplay([turn]).complete([{"content": json.dumps(payload)}], 1000, 5)
    with pytest.raises(ValueError, match="Unknown development"):
        scripts(tmp_path, "unseen")
