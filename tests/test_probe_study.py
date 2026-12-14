"""Paired probe study with exhaustive order enumeration. No external services."""
import csv
import gzip
import itertools
import json
from collections import Counter

import pytest

from ci_agent.observations import read_json
from experiments import probe_study as study
from experiments.check_trace import check


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("probe") / "study"
    study.run(out)
    return out


def test_every_snapshot_order_policy_and_budget_audited(results):
    with (results / "results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = itertools.product(range(1, 5), ("cumulative", "independent"), itertools.permutations(study.COMPONENTS),
                                 [2, 4], ["fixed", "adaptive"])
    actual = [(int(r["scenario"]), r["layout"], tuple(r["registry"].split()), int(r["limit"]), r["policy"])
              for r in rows]
    assert Counter(actual) == Counter(expected)
    assert len({r["sha"] for r in rows}) == 4
    assert all(len({r["sha"] for r in rows if r["scenario"] == str(i)}) == 1 for i in range(1, 5))
    plans = {}
    with gzip.open(results / "traces.jsonl.gz", "rt") as traces:
        for i, (row, line) in enumerate(zip(rows, traces, strict=True), 1):
            report = json.loads(line)
            assert int(row["trace_line"]) == i
            assert report["context"]["sha"] == row["sha"]
            assert report["policy"] == row["policy"]
            assert check(report) == int(row["probes"]) <= int(row["limit"])
            assert report["usage"]["model_calls"] == 1
            assert report["usage"]["verification_runs"] == 0
            assert set(report["graph"]["costs"].values()) == {1}
            assert list(report["graph"]["sources"]) == row["registry"].split()
            assert [step["fact"]["source"] for step in report["trace"]] == row["path"].split()
            assert row["matched"] == row["correct"] == str(bool(row["location"]))
            plan = report["plans"][0]["hypotheses"]
            assert plan == plans.setdefault(row["layout"], plan)
            assert report["diagnosis"] is None
            assert row["status"] == report["status"]
            if row["matched"] == "True":
                match, = report["matched_hypotheses"]
                assert report["status"] == "insufficient_evidence"
                assert row["location"] == row["defect"] == match["location"]
                assert match["cause_verified"] is False and match["evidence"]
            else:
                assert report["status"] == "budget_exhausted" and not report.get("matched_hypotheses")


def test_short_budget_and_negative_control(results):
    summary = read_json(results / "summary.json")
    assert summary["series"] == "synthetic_control" and summary["phase"] == "selector_localization"
    assert summary["scenarios"] == 4 and summary["runs"] == 768 and summary["orders_per_scenario"] == 24
    for limit in ("2", "4"):
        control = summary["layouts"]["independent"][limit]
        assert control["adaptive"] == control["fixed"]
        assert control["adaptive"]["correct"] == (48 if limit == "2" else 96)
    full = summary["layouts"]["cumulative"]["4"]
    assert full["fixed"]["correct"] == full["adaptive"]["correct"] == 96
    assert full["fixed"]["mean_probes"] == 2.6875 and full["adaptive"]["mean_probes"] == 2.25
    both = summary["paired"]["cumulative"]["4"]
    assert both["adaptive_shorter_if_both_correct"] == 45 and both["adaptive_longer_if_both_correct"] == 14
    short = summary["layouts"]["cumulative"]["2"]
    assert short["fixed"]["correct"] == 39 and short["adaptive"]["correct"] == 72
    # At the last component two direct witnesses are needed after the informative first split.
    assert short["adaptive"]["correct_by_defect"]["docs"] == 0
    assert short["fixed"]["correct_by_defect"]["docs"] == 8
    assert summary["paired"]["cumulative"]["2"]["only_fixed_correct"] == 8
    text = (results / "summary.md").read_text(encoding="utf-8")
    assert "16,28 %" in text and "0,00 %" in text and "8/24 | 0/24" in text


def test_changed_evidence_does_not_count_as_a_negative_test(tmp_path):
    revision = study._incident(tmp_path / "project", "core")
    folder = tmp_path / "logs"
    sources, evidence = study._record(folder, revision, "independent")
    (folder / "core.xml").write_bytes((folder / "web.xml").read_bytes())
    scope = {"repository": "local/probe-study", "sha": revision.sha, "run": 1, "attempt": 1}
    graph = study.IncidentGraph({"version": 1, "sources": sources, "scope": scope, "order": [], "transfers": []},
                                revision, evidence)
    with pytest.raises(ValueError, match="trace is invalid"):
        study._trial(revision, evidence, graph, study._plan("independent"), "fixed", 2)


def test_reserve_experiment_controls_and_trace(tmp_path):
    out = tmp_path / "reserve"
    summary = study.run(out, reserve=True)
    assert summary["series"] == "synthetic_reserve"
    assert summary["runs"] == 4 * (24 + 24 + 120) * 2 * 3
    for layout in ("cumulative", "independent"):
        for stats in summary["layouts"][layout].values():
            assert stats["reserve"] == stats["adaptive"]
    short = summary["layouts"]["cross"]["2"]
    assert [short[k]["correct"] for k in ("fixed", "adaptive", "reserve")] == [122, 160, 240]
    assert short["reserve"]["first_wrong_runs"] == 360
    assert short["reserve"]["first_wrong_correct"] == 120
    assert all(not stats["false_matches"] for limits in summary["layouts"].values()
               for group in limits.values() for stats in group.values())
    paired = summary["reserve_vs_adaptive"]["cross"]["2"]
    assert paired["only_reserve_correct"] == 80 and paired["only_adaptive_correct"] == 0
    assert summary["reserve_vs_adaptive"]["cross"]["4"]["both_correct"] == 480
    assert "120/360" in (out / "summary.md").read_text(encoding="utf-8")
    with gzip.open(out / "traces.jsonl.gz", "rt") as traces:
        report = next(r for r in map(json.loads, traces) if r["trace"][-1].get("reserve_candidates"))
    assert check(report) == 2
    assert report["trace"][0]["reserve_candidates"] == []
    report["trace"][-1]["reserve_candidates"] = []
    with pytest.raises(ValueError, match="incorrect reserve candidates"):
        check(report)
