"""A synthetic history exercises the same import and assessment path as the external pilot."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import pytest

from ci_agent import open_verify
from ci_agent.adviser import _wire_packet
from ci_agent.graph_sources import FactReader
from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision, clean, observe
from experiments import cohort, compare, external_assessment, external_cases, external_pilot, rescore_locations
from experiments.open_transfer import _git


WORKFLOW = """jobs:
  build:
    steps:
      - uses: actions/upload-artifact@v4
        with:
          name: output
  full:
    needs: build
    steps:
      - uses: actions/download-artifact@v4
        with:
          name: output
"""
DOWNLOAD = ("Preparing to download the following artifacts:\n- output (ID: 76, Size: 80)\n"
            "Download artifact has finished successfully\n")
PATH = "scripts/evaluate_personas_team.py"


@pytest.fixture
def incident(tmp_path, monkeypatch):
    agent_input, capture = tmp_path / "example", tmp_path / "evidence.json"
    agent_input.mkdir()
    _git(agent_input, "init", "-q", "--initial-branch=main")
    _git(agent_input, "commit", "--allow-empty", "-qm", "base")
    case = external_pilot._PYTHON
    workflow = agent_input / case["workflow"]
    workflow.parent.mkdir(parents=True)
    workflow.write_text(WORKFLOW)
    source = agent_input / PATH
    source.parent.mkdir()
    source.write_text("def main():\n" + "\n" * 649 + "    print(toyota_n_sourced)\n"
                      + "        print(sap_n_sourced)\n    return 0\n")
    _git(agent_input, "add", ".")
    _git(agent_input, "commit", "-qm", "bad")
    scope = {"repository": "example/demo", "sha": Revision(agent_input).sha, "run": 100, "attempt": 2}
    source.write_text("# reference-only material\n")
    _git(agent_input, "commit", "-qam", "future change")
    fixed = Revision(agent_input).sha
    case = {**case, "scope": scope}
    (tmp_path / "jobs").mkdir()
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "jobs/20.log").write_text("Artifact output successfully finalized. Artifact ID 76\n")
    (tmp_path / "jobs/21.log").write_text(DOWNLOAD + "API_KEY=example-private\n" + case["symptom"])
    with ZipFile(tmp_path / "artifacts/76.zip", "w") as archive:
        for i in range(40):
            archive.writestr(f"payload-{i:02}.txt", "private-archive-body")

    def record(identifier, path, **meta):
        return {"id": identifier, "path": path, "scope": scope,
                "sha256": hashlib.sha256((tmp_path / path).read_bytes()).hexdigest(), **meta}

    write_json(capture, {"version": 1, "scope": scope, "workflow": case["workflow"],
                         "jobs": {"build": record(20, "jobs/20.log", conclusion="success"),
                                  "full": record(21, "jobs/21.log", conclusion="failure")},
                         "artifacts": {"output": record(76, "artifacts/76.zip", job="build")}})
    files, private = external_pilot._fixture(case, agent_input, capture)
    for name, value in files.items():
        write_json(tmp_path / name, value)
    write_json(tmp_path / "private.json", {"version": 1, "cases": {case["case"]: {**private, "fix_sha": fixed}}})

    def check(workspace, spec, *args):
        data = (workspace / PATH).read_text()
        assert "reference-only" not in data
        failed = "sap_n_sourced" in data
        body = f'<failure>{case["symptom"]}</failure>' if failed else ""
        (workspace / "check.xml").write_text(
            f'<testsuite><testcase classname="Build" name="check">{body}</testcase></testsuite>')
        return {"name": spec["name"], "state": "failed" if failed else "passed", "matches_failure": failed,
                "_full_output": case["symptom"] if failed else "PASS"}

    monkeypatch.setattr(open_verify, "run_check", check)
    monkeypatch.setattr(compare, "ProcessPoolExecutor", ThreadPoolExecutor)
    return tmp_path / "python-failure.json"


def execute(path, *modes):
    return compare.main(["--external", str(path), "--assessment", str(path.parent / "private.json"),
                         "--out", str(path.parent / "out"), "--short-pilot", "--modes", *modes])


def test_full_import_and_candidate_only_private_grading(incident, monkeypatch):
    root, out = incident.parent, incident.parent / "out"
    loader = external_assessment.load_assessments
    fix = read_json(root / "private.json")["cases"]["python-failure"]["fix_sha"]

    def after_submission(path, ids):
        assert len(list((out / "runs").glob("*/*/*.json"))) == 4
        assert all("evaluation" not in read_json(p) for p in (out / "runs").glob("*/*/*.json"))
        return loader(path, ids)

    monkeypatch.setattr(external_assessment, "load_assessments", after_submission)
    assert execute(incident, "A", "B", "C", "D") == 0
    base = out / "inputs/python-failure"
    revision = Revision(base / "project")
    with pytest.raises(ValueError):
        revision.resolve(fix)
    start = read_json(base / "start.json")
    assert start["workflow"]["order"] == [["build", "full"]]
    assert start["workflow"]["links"][0]["state"] == "confirmed"
    assert start["workflow"]["archives"]["output"]["members"] == 40
    assert start["workflow"]["omitted_transfer_probes"] > 0
    assert len(start["operations"]) <= 128
    graph = read_json(base / "graph.json")
    src = external_cases.evidence(base)
    reader = FactReader(revision, src, graph["sources"], {})
    assert reader.read(start["operations"]["mentions:full:0"]).value == "yes"
    assert reader.read(start["operations"]["contains:archive_76:payload-00.txt"]).value == "yes"
    assert reader.read(start["operations"]["same_bytes:build:full:payload-00.txt"]).value is None
    with pytest.raises(ValueError):
        observe(revision, src, "artifact", {"name": "archive_76.json", "member": "payload-00.txt"})
    assert not list(base.rglob("*.zip"))
    for mode in "ABCD":
        item = read_json(out / f"runs/python-failure/{mode}/001.json")
        assert item["run"]["passed"] is (None if mode == "A" else True)
        if mode != "A":
            assert item["evaluation"]["checks"] == {"verify": "passed", "private_1": "passed"}
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in (".log", ".json", ".md", ".csv"):
            text = p.read_text()
            assert all(value not in text for value in (fix, "private-archive-body", "example-private",
                                                      "Missing counters in the combined verdict"))
    archive_path = root / "comparison.zip"
    with ZipFile(archive_path, "w") as archive:
        for glob in ("*.json", "inputs/*/start.json", "runs/*/*/*.json"):
            for path in out.glob(glob):
                archive.write(path, path.relative_to(out).as_posix())
    monkeypatch.setattr(external_assessment, "load_assessments", loader)
    with pytest.raises(ValueError):
        rescore_locations.audit(archive_path)
    assert rescore_locations.audit(archive_path, root / "private.json")["archived_successes"] == 3
    private = read_json(root / "private.json")
    private["cases"]["python-failure"]["localization"]["symbol"] = "changed"
    write_json(root / "private.json", private)
    with pytest.raises(ValueError, match="Different external assessment"):
        rescore_locations.audit(archive_path, root / "private.json")


@pytest.mark.parametrize("error", ["commit", "repository", "job_attempt", "archive_attempt", "archive_run",
                                   "job_digest", "archive_digest", "workflow", "green", "crossed_job"])
def test_wrong_or_tampered_capture_fails_before_strategy(incident, error):
    path = incident.parent / "evidence.json"
    bundle = read_json(path)
    job = bundle["jobs"]["full"]
    archive = bundle["artifacts"]["output"]
    obj, field, value = {
        "commit": (job["scope"], "sha", "0" * 40), "repository": (bundle["scope"], "repository", "other/repo"),
        "job_attempt": (job["scope"], "attempt", True), "archive_attempt": (archive["scope"], "attempt", 3),
        "archive_run": (archive["scope"], "run", 9), "job_digest": (job, "sha256", "9" * 64),
        "archive_digest": (archive, "sha256", "8" * 64), "workflow": (bundle, "workflow", ".github/workflows/x.yml"),
        "green": (job, "conclusion", "success"), "crossed_job": (archive, "job", "full"),
    }[error]
    obj[field] = value
    write_json(path, bundle)
    with pytest.raises(SystemExit):
        execute(incident, "B")
    assert not (incident.parent / "out/runs").exists()


def test_explicit_graph_skips_yaml_and_keeps_unconfirmed_edges(incident, monkeypatch):
    info = read_json(incident)
    write_json(incident.parent / "manual.json", {"version": 1, "scope": info["scope"], "sources": {},
                                                "order": [], "transfers": [["build", "full", "sample"]]})
    write_json(incident, {**info, "graph": "manual.json"})
    monkeypatch.setattr(external_cases, "workflow_graph", lambda *args: pytest.fail("unexpected YAML parsing"))
    assert execute(incident, "D") == 0
    workflow = read_json(incident.parent / "out/inputs/python-failure/start.json")["workflow"]
    assert workflow["mode"] == "manual" and workflow["links"][0]["state"] == "unconfirmed"


def test_invalid_private_rubric_preserves_receipt(incident):
    write_json(incident.parent / "private.json", {})
    with pytest.raises(SystemExit):
        execute(incident, "B")
    assert (incident.parent / "out/receipt.json").exists()


def test_compact_wire_catalogue_does_not_change_frozen_input():
    paths = [f"file-{i}.txt" for i in range(1000)]
    packet = {"locations": ["failing", *paths], "files": paths, "workflow": {"path": "ci.yml"},
              "diff": "file-998.txt", "log": "failed on file-409.txt"}
    result = _wire_packet("plan", {"context": {"comparison": packet}, "locations": packet["locations"]})
    assert result["locations"] == ["failing", "file-409.txt", "file-998.txt"]
    assert result["context"]["comparison"]["file_count"] == 1000
    assert len(packet["locations"]) == 1001 and "file_count" not in packet


@pytest.mark.parametrize("text", ["password=example-private", "GH_TOKEN: example-private",
                                  'api_key = "example-private"', "https://user:example-private@example.org",
                                  "https://example.org/a?sig=example-private&read=1",
                                  "Authorization: Bearer example-private"])
def test_common_credentials_removed_before_export(text):
    assert "example-private" not in clean(text)
    assert clean(clean(text)) == clean(text)


@pytest.mark.parametrize("spec", [external_pilot._MAKE, external_pilot._PYTHON])
def test_external_development_repositories_do_not_enter_cohort(spec):
    permanent = cohort.PLAN["development"]
    repo = spec["scope"]["repository"].lower()
    assert "https://github.com/" + repo in permanent["repositories"]
    assert repo.split("/")[-1] in permanent["projects"]
    assert spec["family"] in permanent["families"]
    assert spec["scope"]["sha"] in permanent["revisions"].values()
