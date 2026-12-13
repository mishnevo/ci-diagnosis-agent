"""Workflow order and proof of a handoff are separate facts."""
import json

import pytest

from ci_agent.workflow_graph import upload_line, workflow_graph


WORKFLOW = """on: [push]
jobs:
  build:
    steps:
      - uses: actions/upload-artifact@v4
        with:
          name: release
          path: out
  test:
    needs: build
    steps:
      - uses: actions/download-artifact@v5
        with:
          name: release
"""
UPLOAD = ("2026-12-13T15:15:05.0404327Z Artifact release successfully finalized. Artifact ID 314\n"
          "2026-12-13T15:15:05.0405325Z Artifact release has been successfully uploaded! "
          "Final size is 450 bytes. Artifact ID is 314")
PLAN = ("Preparing to download the following artifacts:\n"
        "2026-12-13T15:15:15.8772535Z - release (ID: 314, Size: 450, Expected Digest: sha256:abc)")
DOWNLOAD = PLAN + "\nArtifact download completed successfully.\nDownload artifact has finished successfully"
ARTIFACTS = {"release": {"id": 314, "job": "build", "items": ["a.jar", "dir/b.jar"]}}


def jobs(upload=UPLOAD, download=DOWNLOAD):
    return {"build": {"id": 81, "log": upload}, "test": {"id": 86, "log": download}}


def test_literal_name_and_exact_archive_id_in_both_success_logs():
    graph = workflow_graph(WORKFLOW, jobs(), ARTIFACTS)
    assert graph["order"] == [["build", "test"]]
    assert graph["transfers"] == [["build", "test", "a.jar"], ["build", "test", "dir/b.jar"]]
    link, = graph["links"]
    assert link["state"] == "confirmed"
    assert link["sources"] == {"producer_job": 81, "consumer_job": 86, "artifact_id": 314,
                               "upload_line": 2, "download_line": 2, "completion_line": 4}
    assert "sha256:abc" not in json.dumps(graph)
    assert upload_line(UPLOAD.splitlines()[0], "release", 314) == 1
    assert upload_line(UPLOAD, "release", 31) is None


@pytest.mark.parametrize("logs,artifacts", [
    (jobs(), {}),
    (jobs(), {"release": {**ARTIFACTS["release"], "items": []}}),
    (jobs(), {"release": {**ARTIFACTS["release"], "id": 31}}),
    (jobs(), {"release": {**ARTIFACTS["release"], "job": "elsewhere"}}),
    (jobs(upload=""), ARTIFACTS),
    (jobs(upload=UPLOAD.replace("release", "release-old")), ARTIFACTS),
    (jobs(upload=UPLOAD.replace("314", "3140")), ARTIFACTS),
    (jobs(download=DOWNLOAD.replace("314", "3140")), ARTIFACTS),
    (jobs(download=DOWNLOAD.replace("release", "release-old")), ARTIFACTS),
    (jobs(download=PLAN), ARTIFACTS),
    (jobs(download=PLAN + "\nArtifact download completed successfully."), ARTIFACTS),
    (jobs(download=PLAN + "\n##[error]failed\nDownload artifact has finished successfully"), ARTIFACTS),
    (jobs(download=PLAN + "\n##[group]Run actions/download-artifact@v5\n"
                   + DOWNLOAD.replace("314", "777")), ARTIFACTS),
])
def test_needs_stays_when_handoff_evidence_is_incomplete(logs, artifacts):
    graph = workflow_graph(WORKFLOW, logs, artifacts)
    assert graph["order"] == [["build", "test"]]
    assert graph["transfers"] == []
    link, = graph["links"]
    assert link["state"] == "unconfirmed" and link["reason"]


@pytest.mark.parametrize("selector", [
    "name: ${{ matrix.slot }}", "pattern: release*", "name: release, run-id: 12",
    "artifact-ids: 314", "name: release, repository: other/repo",
])
def test_unsupported_selectors_are_never_resolved_from_plausible_logs(selector):
    doc = WORKFLOW.rsplit("with:", 1)[0] + "with: {" + selector + "}\n"
    doc = doc.replace("name: ${{ matrix.slot }}", "name: '${{ matrix.slot }}'")
    graph = workflow_graph(doc, jobs(), ARTIFACTS)
    assert not graph["transfers"] and graph["links"][0]["state"] == "unconfirmed"
    assert selector not in json.dumps(graph)


def test_partial_capture_keeps_only_observed_jobs_and_preserves_yaml_strings():
    workflow = """jobs:
  on: {steps: []}
  a: {needs: on}
  b: {needs: [on, a, other]}
  other: {steps: []}
"""
    logs = {k: {"id": i, "log": ""} for i, k in enumerate(["on", "a", "b"], 1)}
    graph = workflow_graph(workflow, logs, {})
    assert graph == {"order": [["on", "a"], ["on", "b"], ["a", "b"]], "transfers": [], "links": []}
    partial = workflow_graph(WORKFLOW, {"test": jobs()["test"]}, ARTIFACTS)
    assert not partial["order"] and not partial["transfers"]
    assert partial["links"][0]["state"] == "unconfirmed"


@pytest.mark.parametrize("workflow", [
    "jobs: [",
    "jobs: {build: {}, test: {}, test: {}}",
    "jobs: {build: &a {}, test: *a}",
    "jobs: {build: !!python/object/apply:value [], test: {}}",
    "jobs: {build: {needs: test}, test: {needs: build}}",
    "jobs: {build: {}, test: {needs: {build: true}}}",
    "jobs: {build: {}, other: {}}",
])
def test_invalid_or_ambiguous_workflows_are_rejected(workflow):
    with pytest.raises(ValueError):
        workflow_graph(workflow, jobs(), {})


def test_repeated_numeric_job_id_cannot_be_used_as_both_ends():
    records = jobs()
    records["test"]["id"] = 81
    with pytest.raises(ValueError):
        workflow_graph(WORKFLOW, records, ARTIFACTS)


def test_success_lines_must_belong_to_artifact_actions_in_runner_logs():
    def group(command):
        return f"2026-12-13T15:15:05Z ##[group]Run {command}\n##[endgroup]\n"

    upload = group("actions/upload-artifact@v4") + UPLOAD
    download = group("actions/download-artifact@v5") + DOWNLOAD
    graph = workflow_graph(WORKFLOW, jobs(upload, download), ARTIFACTS)
    assert graph["links"][0]["state"] == "confirmed"
    for logs in [jobs(group("echo hello") + UPLOAD, download),
                 jobs(upload, group("actions/checkout@v4") + DOWNLOAD),
                 jobs(upload, group("actions/download-artifact@v5") + PLAN + "\n" + group("echo hello")
                      + "Download artifact has finished successfully")]:
        result = workflow_graph(WORKFLOW, logs, ARTIFACTS)
        assert not result["transfers"] and result["links"][0]["state"] == "unconfirmed"


@pytest.mark.parametrize("plan", [
    PLAN.splitlines()[1], PLAN + "\n- other (ID: 452, Size: 175)", PLAN + "\n[log truncated]",
    PLAN + "\nArtifact download completed successfully.\n##[warning]Digest mismatch",
])
def test_do_not_join_ambiguous_or_damaged_records(plan):
    logs = jobs(download=plan + "\nDownload artifact has finished successfully")
    assert not workflow_graph(WORKFLOW, logs, ARTIFACTS)["transfers"]


def test_literal_matrix_name_does_not_override_another_instances_id():
    doc = WORKFLOW.replace("  build:\n", "  build:\n    strategy: {matrix: {os: [linux, macos]}}\n")
    assert workflow_graph(doc, jobs(), ARTIFACTS)["transfers"]
    wrong_instance = jobs(download=DOWNLOAD.replace("314", "400"))
    assert not workflow_graph(doc, wrong_instance, ARTIFACTS)["transfers"]


@pytest.mark.parametrize("changes", [
    {"id": True}, {"job": None}, {"items": ["../x"]}, {"items": ["x", "x"]}, {"items": None}
])
def test_invalid_capture_metadata_fails_closed(changes):
    with pytest.raises(ValueError):
        workflow_graph(WORKFLOW, jobs(), {"release": {**ARTIFACTS["release"], **changes}})
