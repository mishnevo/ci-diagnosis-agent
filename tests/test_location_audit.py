"""T9 scores only declared fields, even when the verifier accepted the repair."""
import hashlib
import json
from zipfile import ZipFile

import pytest

from experiments.compare_cases import digest
from experiments.compare_evaluator import answer_key, localization_scores
from experiments.compare_summary import localization_counts
from experiments.rescore_locations import audit, main

SHA = "a" * 40
PACKET = {"sha": SHA, "locations": ["publish", "consume", "ci.json", "contract.json"],
          "stages": ["publish", "consume"], "files": ["ci.json", "contract.json"]}


@pytest.mark.parametrize("reply,expected", [
    ({"location": "ci.json"}, ("missing", "match", "missing")),
    ({"location": "ci.json", "localization": None}, ("missing", "match", "missing")),
    ({"location": "publish"}, ("mismatch", "missing", "missing")),
    ({"location": "contract.json"}, ("missing", "mismatch", "missing")),
    ({"location": "consume", "localization": {"file": "ci.json", "symbol": "publish_name"}},
     ("match", "match", "mismatch")),
    ({"location": "ci.json", "localization": {"stage": "publish", "symbol": "consume_name"}},
     ("mismatch", "match", "match")),
    ({}, ("missing", "missing", "missing")),
])
def test_scores_never_use_patch_or_free_text(reply, expected):
    proposal = {**reply, "cause": "consume ci.json consume_name", "patch": "consume ci.json consume_name"}
    result = localization_scores(answer_key("03", SHA), proposal, PACKET)
    assert (result["stage"], result["file"], result["symbol"]) == expected


def test_inapplicable_is_not_an_error_or_an_unreported_label():
    result = localization_scores(answer_key("05", SHA), {"location": "ci.json"}, PACKET)
    assert result == {"stage": "not_applicable", "file": "match", "symbol": "missing"}
    rows = [{"localization_stage": result["stage"]}, {"localization_stage": None}]
    assert localization_counts(rows)["stage"] == {"not_applicable": 1}


def legacy_archive(path, change=None):
    packet = {k: PACKET[k] for k in ("sha", "locations")}
    sources = {"publish": {"kind": "log"}, "consume": {"kind": "log"}, "ci.json": {"kind": "file"}}
    settings = {"series": "development", "version": 2, "modes": list("ABCD"), "repeats": 1}
    case = {"case": "03", "sha": SHA, "start_sha256": digest(packet)}
    files = {"manifest.json": {"settings": settings, "settings_sha256": digest(settings), "cases": [case]},
             "inputs/03/start.json": packet, "inputs/03/graph.json": {"scope": {"sha": SHA}, "sources": sources}}
    for mode in settings["modes"]:
        run = {**case, "repeat": 1, "mode": mode, "settings_sha256": digest(settings),
               "localized": mode == "A", "passed": True, "supported": True}
        proposal = {"sha": SHA, "location": "consume" if mode == "A" else "ci.json"}
        files[f"runs/03/{mode}/001.json"] = {"run": run, "proposal": proposal}
    if change:
        change(files)
    with ZipFile(path, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, json.dumps(value))


def test_legacy_audit_read_only_preserves_outcomes(tmp_path):
    path, out = tmp_path / "pilot.zip", tmp_path / "audit.json"
    legacy_archive(path)
    original = path.read_bytes()
    main([str(path), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert report["runs"] == report["archived_successes"] == 4 and report["legacy_matches"] == 1
    assert report["localization"] == {"stage": {"match": 1, "missing": 3},
                                      "file": {"match": 3, "missing": 1}, "symbol": {"missing": 4}}
    with pytest.raises(SystemExit):
        main([str(path), "--out", str(path)])
    assert path.read_bytes() == original


@pytest.mark.parametrize("change", [
    lambda d: d["inputs/03/start.json"].update(log="changed"),
    lambda d: d["inputs/03/graph.json"]["scope"].update(sha="other"),
    lambda d: d["manifest.json"]["settings"].update(modes=["A"]),
    lambda d: d["runs/03/C/001.json"]["proposal"].update(sha="other"),
    lambda d: d["runs/03/B/001.json"]["proposal"].update(location="consume"),
    lambda d: d["runs/03/D/001.json"]["run"].update(mode="C"),
    lambda d: d["runs/03/B/001.json"]["proposal"].update(localization={"stage": "ci.json"}),
])
def test_audit_rejects_mixed_inputs(tmp_path, change):
    path = tmp_path / "pilot.zip"
    legacy_archive(path, change)
    with pytest.raises(ValueError):
        audit(path)
