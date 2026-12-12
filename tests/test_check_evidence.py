import hashlib
import io
import os
from zipfile import ZipFile

import pytest

from ci_agent.check_evidence import collect_evidence, collect_failure, validate_evidence
from ci_agent.open_sources import MAX_TEXT


TEST = "project.Suite#boundary"
JUNIT = {"path": "tests.xml", "tests": [TEST]}
ARTIFACT = {"path": "service.jar", "sha256": "1" * 64, "members": ["service.properties"]}
CASE = '<testcase classname="project.Suite" name="boundary">{}</testcase>'


def archive(name="service.properties", value=b"enabled=true"):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as jar:
        jar.writestr(name, value)
    return buf.getvalue()


def report(content=""):
    return "<testsuite tests='1'>" + CASE.format(content) + "</testsuite>"


def test_conditions_are_independent(tmp_path):
    payload = archive()
    spec = {**ARTIFACT, "sha256": hashlib.sha256(payload).hexdigest()}
    check = {"junit": JUNIT, "artifact": spec, "name": "transfer"}
    validate_evidence(check)
    assert collect_evidence(tmp_path, {"name": "other"}) == {}
    (tmp_path / "tests.xml").write_text("<testsuites tests='1'>" + report() + "</testsuites>")
    first = collect_evidence(tmp_path, check)
    assert first["J"]["state"] == "passed" and first["A"]["state"] == "unknown"
    (tmp_path / "service.jar").write_bytes(payload)
    assert collect_evidence(tmp_path, check)["A"]["state"] == "passed"
    (tmp_path / "service.jar").write_bytes(archive(value=b"substituted"))
    changed = collect_evidence(tmp_path, check)
    assert changed["J"]["state"] == "passed" and changed["A"]["state"] == "failed"
    assert "SHA-256" in changed["A"]["detail"]


@pytest.mark.parametrize("spec", [
    {"junit": None}, {"junit": {**JUNIT, "tests": []}}, {"junit": {**JUNIT, "tests": [TEST, TEST]}},
    {"junit": {**JUNIT, "tests": [42]}}, {"junit": {**JUNIT, "tests": ["method"]}},
    {"junit": {**JUNIT, "path": "../outside"}}, {"junit": {**JUNIT, "typo": 0}},
    {"artifact": {**ARTIFACT, "path": "/absolute"}}, {"artifact": {**ARTIFACT, "sha256": "invalid"}},
    {"artifact": {**ARTIFACT, "members": []}}, {"artifact": {**ARTIFACT, "members": ["../outside"]}},
    {"artifact": {**ARTIFACT, "path": JUNIT["path"]}, "junit": JUNIT},
])
def test_bad_declarations(spec):
    with pytest.raises(ValueError):
        validate_evidence(spec)


@pytest.mark.parametrize("xml", [
    report("<failure/>"), report("<error/>"), report("<skipped/>"),
    report().replace("boundary", "other"), report().replace("<testcase ", '<testcase status="notrun" '),
    report().replace("<testcase ", '<testcase result="suppressed" '),
    report().replace("<testcase ", '<testcase executed="false" '),
])
def test_missing_skipped_or_failing_required_case(tmp_path, xml):
    (tmp_path / "tests.xml").write_text(xml)
    assert collect_evidence(tmp_path, {"junit": JUNIT})["J"]["state"] == "failed"


@pytest.mark.parametrize("xml", [
    "PASS", report()[:-3], report().replace("tests='1'", "tests='2'"),
    report().replace("tests='1'", "failures='1'"), report('<unexpected/>'),
    report().replace("tests='1'", "disabled='1'"),
    report("<failure/>").replace("<testcase ", '<testcase status="passed" '),
    report().replace(' classname="project.Suite"', ''), "<testsuites>" + report() * 2 + "</testsuites>",
    '<!DOCTYPE testsuite [<!ENTITY x "x">]>' + report(), report() + " " * MAX_TEXT,
])
def test_inconclusive_reports_cannot_prove_success_or_control_failure(tmp_path, xml):
    (tmp_path / "tests.xml").write_text(xml)
    assert collect_evidence(tmp_path, {"junit": JUNIT})["J"]["state"] == "unknown"
    assert collect_failure(tmp_path, JUNIT, TEST)["state"] == "unknown"


def test_control_requires_an_assertion_failure_of_the_named_test(tmp_path):
    assert collect_failure(tmp_path, JUNIT, TEST)["state"] == "unknown"
    for content in ["", "<skipped/>", "<error/>", '<failure message="mismatch"/>']:
        (tmp_path / "tests.xml").write_text(report(content))
        expected = "passed" if content.startswith("<failure") else "failed"
        assert collect_failure(tmp_path, JUNIT, TEST)["state"] == expected
    (tmp_path / "tests.xml").write_text(report("<failure/>").replace("boundary", "other"))
    assert collect_failure(tmp_path, JUNIT, TEST)["state"] == "failed"


@pytest.mark.parametrize("payload", [
    b"PASS", archive("wrong.txt"), archive(value=b""), archive("../outside"),
    archive()[:-20], archive().replace(b"enabled=true", b"enabled=nope"),
])
def test_matching_digest_is_not_proof_of_a_usable_jar(tmp_path, payload):
    (tmp_path / "service.jar").write_bytes(payload)
    check = {"artifact": {**ARTIFACT, "sha256": hashlib.sha256(payload).hexdigest()}}
    assert collect_evidence(tmp_path, check)["A"]["state"] == "failed"


def test_new_report_cannot_be_a_link_or_pipe(tmp_path):
    workspace = tmp_path / "work"
    workspace.mkdir()
    original = tmp_path / "original.xml"
    original.write_text(report())
    (workspace / "parent").symlink_to(tmp_path, target_is_directory=True)
    (workspace / "link").symlink_to(original)
    (workspace / "hardlink").hardlink_to(original)
    os.mkfifo(workspace / "pipe")
    for path in ("parent/original.xml", "link", "hardlink", "pipe"):
        result = collect_evidence(workspace, {"junit": {**JUNIT, "path": path}})
        assert result["J"]["state"] == "unknown"
