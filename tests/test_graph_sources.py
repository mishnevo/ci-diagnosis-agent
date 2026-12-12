import hashlib
import json
from unittest.mock import Mock
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from ci_agent.graph_sources import FactReader
from ci_agent.investigation import Unavailable
from ci_agent.open_sources import MAX_BLOB, Evidence, Revision
from experiments.open_transfer import STAGES, prepare


ITEM = "service-2.0.jar"
LOG = {"kind": "log", "name": "build.log", "stage": "produce"}
ZIP = {"kind": "artifact", "name": "bundle.zip"}
EMPTY = 'CI-TRANSFER produce {"inventory":{}}'


def contains(alias, item=ITEM):
    return {"op": "contains", "source": alias, "item": item}


def test_real_incident_reads_only_selected_sources_at_failed_revision(tmp_path):
    prepare(tmp_path, "c")
    revision = Revision(tmp_path / "project")
    (revision.root / "ci.json").write_bytes(Revision(revision.root, revision.base).file("ci.json"))
    evidence = Mock(wraps=Evidence((tmp_path / "logs").iterdir()))
    sources = {op: {"kind": "log", "name": op + ".log", "stage": op} for op in STAGES}
    sources["config"] = {"kind": "file", "path": "ci.json"}
    reader = FactReader(revision, evidence, sources, {})
    assert reader.read(contains("produce.log")).value is None
    for path, expected in [("build_name", "yes"), ("consume_name", "no")]:
        fact = reader.read({"op": "equals", "source": "config", "path": path, "item": ITEM})
        assert (fact.source, fact.value) == ("config", expected)
    evidence.log.assert_not_called()
    assert reader.read(contains("consume")).value == "yes"
    assert reader.read(contains("consume", "service-1.0.jar")).value == "no"
    evidence.log.assert_called_once_with("consume.log")


@pytest.mark.parametrize("text", [
    "JAR not found", "1: " + EMPTY, "CI-TRANSFER receive {\"inventory\":{}}", "CI-TRANSFER produce {",
    EMPTY + "\n" + EMPTY, 'CI-TRANSFER produce {"inventory":{},"inventory":{}}',
    'CI-TRANSFER produce {"inventory":{"other":"bad"}}', 'CI-TRANSFER produce {"complete":false,"inventory":{}}',
])
def test_missing_partial_or_ambiguous_stage_record_is_unknown(text):
    evidence = Mock()
    evidence.log.return_value = text.encode()
    fact = FactReader(None, evidence, {"build": LOG}, {}).read(contains("build"))
    assert fact.value is None and fact.detail


def test_failed_read_is_private_and_cached_only_for_one_reader():
    evidence = Mock()
    evidence.log.side_effect = [Unavailable("Authorization: Bearer private-token"), EMPTY.encode()]
    reader = FactReader(None, evidence, {"build": LOG}, {})
    for item in (ITEM, "other.jar"):
        fact = reader.read(contains("build", item))
        assert fact.value is None and fact.detail and "private-token" not in repr(fact)
    evidence.log.assert_called_once_with(LOG["name"])
    assert FactReader(None, evidence, {"build": LOG}, {}).read(contains("build")).value == "no"


def test_stages_share_one_read_but_have_independent_inventories():
    evidence = Mock()
    published = json.dumps({"inventory": {ITEM: "a" * 64}})
    evidence.log.return_value = (EMPTY + "\nCI-TRANSFER publish " + published).encode()
    sources = {"build": LOG, "upload": {**LOG, "stage": "publish"}}
    reader = FactReader(None, evidence, sources, {})
    assert reader.read(contains("upload")).value == "yes"
    assert reader.read(contains("build")).value == "no"
    assert reader.read({"op": "same_bytes", "source": "build", "other": "upload", "item": ITEM}).value is None
    evidence.log.assert_called_once_with(LOG["name"])


def test_verification_logs_are_live_and_distinct():
    logs = {"@original/build": EMPTY}
    sources = {name: {**LOG, "name": f"@{name}/build"} for name in ("original", "candidate1")}
    evidence = Mock()
    reader = FactReader(None, evidence, sources, logs)
    assert reader.read(contains("original")).value == "no"
    assert reader.read(contains("candidate1")).value is None
    logs["@candidate1/build"] = "CI-TRANSFER produce " + json.dumps({"inventory": {ITEM: "a" * 64}})
    assert reader.read(contains("candidate1")).value == "yes"
    evidence.log.assert_not_called()


def test_api_budget_exhaustion_is_distinct_from_an_empty_archive():
    evidence = Mock()
    evidence.archive.side_effect = Unavailable("GitHub API budget exhausted")
    reader = FactReader(None, evidence, {"upload": ZIP}, {})
    fact = reader.read(contains("upload"))
    assert fact.value is None and "budget exhausted" in fact.detail


@pytest.mark.parametrize("path,data", [
    ("config.json", b'{"build":{"name":"private-value","count":1}}'),
    ("config.toml", b'[build]\nname="private-value"\ncount=1\n'),
])
def test_nested_setting_is_strict_and_does_not_disclose_values(path, data):
    revision = Mock()
    revision.file.return_value = data
    reader = FactReader(revision, None, {"settings": {"kind": "file", "path": path}}, {})
    for key, expected in [("name", "no"), ("missing", None), ("count", None)]:
        fact = reader.read({"op": "equals", "source": "settings", "item": "1", "path": "build." + key})
        assert fact.value == expected and fact.detail and "private-value" not in repr(fact)
    revision.file.assert_called_once_with(path)


@pytest.mark.parametrize("path,data", [
    ("bad.json", b'{"key":"a","key":"b"}'), ("bad.toml", b'key="a"\nkey="b"'),
    ("bad.yml", b'{"key":"a"}'),
])
def test_ambiguous_or_unsupported_setting_is_unknown(path, data):
    revision = Mock()
    revision.file.return_value = data
    reader = FactReader(revision, None, {"config": {"kind": "file", "path": path}}, {})
    assert reader.read({"op": "equals", "source": "config", "path": "key", "item": "a"}).value is None


@pytest.mark.parametrize("payload,expected", [(b"jar", "yes"), (b"different", "no"), (None, None)])
def test_compare_timestamped_inventory_and_zip_by_exact_name(tmp_path, payload, expected):
    log, archive = tmp_path / LOG["name"], tmp_path / ZIP["name"]
    record = json.dumps({"inventory": {ITEM: hashlib.sha256(b"jar").hexdigest()}})
    log.write_bytes(("info\n" * 40 + "2026-01-01T10:10:00.1234567Z CI-TRANSFER produce " + record + "\r\n").encode())
    with ZipFile(archive, "w") as z:
        z.writestr("nested/" + ITEM, b"jar")
        if payload is not None:
            z.writestr(ITEM, payload)
    sources = {"job": {**LOG, "sha256": hashlib.sha256(log.read_bytes()).hexdigest()},
               "bundle": {**ZIP, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}}
    evidence = Mock(wraps=Evidence([log], [archive]))
    reader = FactReader(None, evidence, sources, {})
    assert reader.read(contains("job")).value == "yes"
    assert reader.read(contains("bundle")).value == ("yes" if payload is not None else "no")
    same = reader.read({"op": "same_bytes", "source": "job", "other": "bundle", "item": ITEM})
    assert (same.source, same.value) == ("job + bundle", expected) and same.detail
    evidence.log.assert_called_once_with(log.name)
    evidence.archive.assert_called_once_with(archive.name)
    for alias, spec in sources.items():
        changed = FactReader(None, evidence, {alias: {**spec, "sha256": "0" * 64}}, {})
        assert changed.read(contains(alias)).value is None


@pytest.mark.parametrize("issue", ["truncated", "duplicate", "oversize"])
def test_unsafe_zip_is_unknown(tmp_path, issue):
    archive = tmp_path / ZIP["name"]
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        z.writestr(ITEM, b"x" * (MAX_BLOB + 1) if issue == "oversize" else b"x")
        if issue == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate name"):
                z.writestr(ITEM, b"y")
    if issue == "truncated":
        archive.write_bytes(archive.read_bytes()[:-10])
    fact = FactReader(None, Evidence(artifacts=[archive]), {"bundle": ZIP}, {}).read(contains("bundle"))
    assert fact.value is None and fact.detail
