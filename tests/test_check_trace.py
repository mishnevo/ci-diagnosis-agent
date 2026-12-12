import json
import sys

import pytest

from experiments.check_trace import check, main


def report(policy="adaptive"):
    costs = {"unused": 1, "slow": 2, "fast": 1}
    operations = {key: {"op": "contains", "source": key, "item": "jar"} for key in costs}
    first, second = ("fast", "slow") if policy == "adaptive" else ("slow", "fast")
    hypotheses = [{"key": key, "cause": key, "location": "build",
                   "predictions": {"slow": [value], "fast": [value]}, "required": ["slow", "fast"]}
                  for key, value in (("a", "yes"), ("b", "no"))]
    late = {"key": "c", "cause": "c", "location": "deploy",
            "predictions": {first: ["no"]}, "required": [first]}
    steps = [
        {"plan": 0, "probe": first, "before": ["a", "b"], "after": ["a"],
         "remaining_seconds": 10, "remaining_probes": 2, "scores": {"fast": 1, "slow": 0.5},
         "separated_pairs": 1, "observation": "E1", "fact": {"value": "yes", "source": first, "detail": ""}},
        {"plan": 1, "probe": second, "before": ["a"], "after": ["a"],
         "remaining_seconds": 8, "remaining_probes": 1, "scores": {second: 0}, "separated_pairs": 0,
         "observation": "E2", "fact": {"value": None, "source": second, "detail": "unavailable"}},
    ]
    observations = {s["observation"]: {"probe": s["probe"], "fact": s["fact"].copy()} for s in steps}
    observations["E3"] = {"tool": "file", "text": "repair context"}
    return {"policy": policy, "graph": {"operations": operations, "costs": costs, "probe_order": list(operations)},
            "plans": [{"hypotheses": hypotheses}, {"hypotheses": hypotheses + [late]}],
            "trace": steps, "observations": observations}


@pytest.mark.parametrize("policy", ["fixed", "adaptive"])
def test_replay_rechecks_new_hypotheses_and_keeps_unknown_facts(policy):
    assert check(json.loads(json.dumps(report(policy), sort_keys=True))) == 2


@pytest.mark.parametrize("change", [
    {"probe": "slow"}, {"before": ["b"]}, {"after": ["b"]}, {"separated_pairs": 0},
    {"scores": {"fast": 1}}, {"remaining_probes": 0}, {"remaining_seconds": 0.2},
    {"plan": -1}, {"observation": "E2"}, {"rejected": {}}, {"remaining_after": {"seconds": 9, "probes": 2}},
])
def test_reject_inconsistent_step(change):
    data = report()
    data["trace"][0].update(change)
    with pytest.raises(ValueError):
        check(data)


def test_reject_changed_observation_or_missing_step():
    data = report()
    data["observations"]["E2"]["fact"]["detail"] = "changed"
    with pytest.raises(ValueError, match="observation"):
        check(data)
    data["trace"].pop()
    with pytest.raises(ValueError, match="missing"):
        check(data)


def test_reject_dropped_hypothesis():
    data = report()
    del data["plans"][1]["hypotheses"][1]
    with pytest.raises(ValueError, match="hypotheses"):
        check(data)


def test_cli_reads_saved_json(tmp_path, monkeypatch, capsys):
    path = tmp_path / "investigation.json"
    path.write_text(json.dumps(report()), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["check_trace", str(path)])
    main()
    assert "Verified 2" in capsys.readouterr().out
