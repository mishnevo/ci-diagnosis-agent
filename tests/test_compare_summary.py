import csv

import pytest

from ci_agent.observations import read_json
from experiments.compare_summary import write_summary


def run(case, mode, repeat=1, **overrides):
    row = dict(case=case, mode=mode, repeat=repeat, family="transfer", provider="replay", sha="abc",
               supported=True, status="proposed", reason="", evaluation_status="checked",
               localized=True, verified_repair=True, useful_recommendation=None, justified_refusal=None,
               passed=True, elapsed_seconds=3.0, probes=4, model_calls=1, reported_tokens=None, cost_usd=None,
               report=f"runs/{case}/{mode}/{repeat}/raw.json")
    return {**row, **overrides}


def test_unique_cases_and_repeats_are_not_interchangeable(tmp_path):
    rows = [run("x", "C", cost_usd=0.1), run("x", "C", 2, cost_usd=0.2),
            run("y", "C", probes=7, localized=False, verified_repair=False, passed=False, status="provider_error"),
            run("z", "C", supported=False, status="unsupported", localized=None, verified_repair=None, passed=None)]
    summary = write_summary(tmp_path, rows + rows[:1])
    assert read_json(tmp_path / "summary.json") == summary
    assert (summary["runs"], summary["duplicates_ignored"], summary["cases"]) == (4, 1, 3)
    group = summary["modes"]["C"]
    assert group["support_rate"] == pytest.approx(2 / 3)
    assert group["statuses"] == {"proposed": 2, "provider_error": 1, "unsupported": 1}
    assert group["provider_errors"] == 1 and group["supported_runs"] == 3
    assert group["metrics"]["localized"] == {"runs": 3, "cases": 2, "successful_runs": 2, "rate": 0.5}
    assert group["metrics"]["useful_recommendation"]["rate"] is None
    assert group["metrics"]["probes"]["mean"] == 5.5
    assert group["costs"]["known_usd"] == pytest.approx(0.3)
    assert group["costs"]["total_usd"] is None and group["costs"]["known_runs"] == 2
    md = (tmp_path / "summary.md").read_text()
    assert "50,0 % (2)" in md and "Replay" in md
    with (tmp_path / "results.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 4


def test_pairing_excludes_unsupported_missing_and_different_revisions(tmp_path):
    records = [
        run("x", "C", probes=10), run("x", "C", 2, probes=50), run("x", "C", 3, probes=1),
        run("x", "D", probes=4), run("x", "D", 2, probes=6, passed=False, status="budget_exhausted"),
        run("y", "C", probes=6), run("y", "D", probes=2, reported_tokens=50),
        run("z", "C", probes=1, supported=False), run("z", "D", probes=100),
        run("x", "D-fixed", probes=7), run("y", "D-fixed", sha="other", probes=99)]
    report = write_summary(tmp_path, records)
    overall = report["pairs"]["C/D"]
    assert overall["cases"] == 2 and overall["paired_runs"] == 3
    assert overall["metrics"]["probes"] == {"cases": 2, "pairs": 3, "left": 18, "right": 3.5,
                                             "right_minus_left": -14.5}
    assert overall["metrics"]["passed"]["right"] == 0.75
    assert overall["metrics"]["reported_tokens"]["right"] is None
    order = report["pairs"]["D/D-fixed"]
    assert order["paired_runs"] == order["cases"] == 1
    assert order["metrics"]["probes"]["right_minus_left"] == 3
    assert report["modes"]["D"]["budget_errors"] == 1
    assert order["matching_plans"]["paired_runs"] == 0


def test_same_plan_comparison_excludes_missing_hashes_and_weights_scenarios_equally(tmp_path):
    rows = []
    for case, repeat, adaptive, fixed, probes in [
        ("06", 1, "a", "a", 3), ("06", 2, "b", "b", 5), ("06", 3, "c", "d", 400),
        ("07", 1, "e", "e", 2), ("07", 2, "", "", 100), ("07", 3, None, None, 200),
    ]:
        rows += [run(case, "D", repeat, plans_sha256=adaptive, probes=probes, passed=case == "06"),
                 run(case, "D-fixed", repeat, plans_sha256=fixed)]
    report = write_summary(tmp_path, rows)
    overall = report["pairs"]["D/D-fixed"]
    assert overall["paired_runs"] == 6 and overall["cases"] == 2
    same = overall["matching_plans"]
    assert same["paired_runs"] == 3 and same["cases"] == 2
    assert same["metrics"]["probes"]["left"] == 3
    assert same["metrics"]["probes"]["right"] == 4
    assert same["metrics"]["passed"]["left"] == 0.5
    assert same["metrics"]["passed"]["right"] == 1
    md = (tmp_path / "summary.md").read_text()
    assert "Таких пар — 3 из 6" in md and "Сценариев в отладочной серии — 2" in md


def test_missing_provider_configuration_separate_from_request_errors(tmp_path):
    rows = [run("x", "C", supported=False, status="provider_unavailable"),
            run("y", "C", status="provider_error", passed=False)]
    group = write_summary(tmp_path, rows)["modes"]["C"]
    assert group["provider_errors"] == group["unavailable_runs"] == 1
    assert "Недоступно" in (tmp_path / "summary.md").read_text()


def test_export_preserves_unknowns_columns_paths_and_plain_text(tmp_path):
    rows = [run("one", "C", reason='  =1+1', detail="+formula", status="@cmd"),
            run("two", "C", reason="\t-CMD", detail="текст,\nстрока", status="ok", cost_usd=0)]
    rows[1] = dict(reversed(list(rows[1].items())))
    write_summary(tmp_path, rows)
    with (tmp_path / "results.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        first, second = list(reader)
        assert reader.fieldnames == list(rows[0])
    assert first["report"] == "runs/one/C/1/raw.json"
    assert first["cost_usd"] == first["reported_tokens"] == "" and second["cost_usd"] == "0"
    assert all(value.startswith("'") for value in (first["detail"], first["status"], first["reason"], second["reason"]))
    assert second["detail"] == rows[1]["detail"]


def test_unavailable_pair_is_not_a_zero_score(tmp_path):
    result = write_summary(tmp_path, [run("one", m, supported=False) for m in ("C", "D")])
    assert result["pairs"]["C/D"]["metrics"]["passed"]["right_minus_left"] is None
    assert result["modes"]["D"]["metrics"]["passed"]["rate"] is None
    assert result["modes"]["C"]["costs"]["total_usd"] is None


def test_conflicting_duplicates_and_column_drift_are_errors(tmp_path):
    initial = run("one", "C")
    for rows in ([], [initial, run("one", "C", passed=False)], [initial, run("two", "C", extra=0)]):
        with pytest.raises(ValueError):
            write_summary(tmp_path, rows)
