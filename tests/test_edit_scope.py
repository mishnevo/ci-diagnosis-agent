import json

import pytest

from ci_agent.edit_scope import UnsupportedEdit, check_constraints, check_fields, validate_constraints, validate_fields
from ci_agent.open_sources import MAX_TEXT


def test_literal_keys_and_nested_fields_are_distinct():
    path = "ci/settings.json"
    before = b'{"a.b":1, "a":{"b":2}, "c":true, "z":[null, 1, {"ok":false}]}'
    after = b'{"a":{"b":3}, "a.b":1, "z":[null,1,{"ok":false}], "c":false}'
    allowed = {path: [["c"], ["a.b"], ["a", "b"]]}
    assert check_fields(path, before, after, allowed) == [["c"], ["a", "b"]]
    with pytest.raises(ValueError, match="protected"):
        check_fields(path, before, after, {path: [["a.b"], ["c"]]})


def test_toml_checks_every_parameter_including_arrays_of_tables():
    before = b'[ci]\nformat = "zip"\n[[check]]\nrequired = true\n'
    after = b'ci.format = "gztar"\n[[check]]\nrequired = true\n'
    fields = {"ci.toml": [["ci", "format"]]}
    assert check_fields("ci.toml", before, after, fields) == [["ci", "format"]]
    with pytest.raises(ValueError, match="protected"):
        check_fields("ci.toml", before, after.replace(b"true", b"false"), fields)


@pytest.mark.parametrize("old,new", [
    (True, 1), (0, False), (2, 2.0), ("17", 17), (None, 1),
    ([], [1]), ([True], [1]), ([{"k": 1}], [{"k": 2}]), ({"x": 1}, {"x": 2}),
])
def test_only_same_type_existing_scalar_can_change(old, new):
    def config(value):
        return json.dumps({"target": value}).encode()
    with pytest.raises(ValueError):
        check_fields("a.json", config(old), config(new), {"a.json": [["target"]]})


def test_protected_floats_do_not_lose_precision():
    before = b'{"x": 1, "limit": 1.0000000000000000001}'
    after = b'{"x": 2, "limit": 1.0000000000000000002}'
    with pytest.raises(ValueError, match="protected"):
        check_fields("a.json", before, after, {"a.json": [["x"]]})


@pytest.mark.parametrize("after", [
    b'{"x":2}', b'{"x":2,"k":1,"skip":true}', b'{"k":1, "x":1}', b'[2,1]',
    b'{"x":2,"k":true}', b'{"x":2,"k":"secret-value","k":1}', b'{"x":NaN,"k":1}',
    b'{"x":1e999,"k":1}', b'{"x":2,"k":1}\xff', b' ' * (MAX_TEXT + 1),
])
def test_malformed_or_unauthorized_candidate_does_not_expose_values(after):
    with pytest.raises(ValueError) as caught:
        check_fields("a.json", b'{"x":1,"k":1}', after, {"a.json": [["x"]]})
    assert "secret-value" not in str(caught.value)


@pytest.mark.parametrize("path,data", [
    ("a.toml", b'x = "secret-value"\nx = 2\n'), ("a.toml", b'x = +inf\n'),
    ("a.json", b'{"obj":{"x":1,"x":2}}'), ("a.json", b"[" * 1500 + b"]" * 1500),
])
def test_original_must_also_be_unambiguous(path, data):
    with pytest.raises(ValueError, match="ambiguous"):
        check_fields(path, data, b"", {path: [["x"]]})


@pytest.mark.parametrize("fields", [
    None, [], {"../a.json": [["x"]]}, {"*.json": [["x"]]}, {"/a.json": [["x"]]},
    {"a.json": []}, {"a.json": ["x"]}, {"a.json": [[]]}, {"a.json": [["x", 0]]},
    {"a.json": [[" "]]}, {"a.json": [["x"], ["x"]]}, {"a.json": [["x"] * 65]},
])
def test_invalid_contract(fields):
    with pytest.raises(ValueError):
        validate_fields(fields)


def test_missing_selector_and_unsupported_format():
    validate_fields({})
    fields = {"build.yml": [["ci"]], "a.json": [["x"], ["missing"]]}
    validate_fields(fields)
    with pytest.raises(UnsupportedEdit):
        check_fields("build.yml", b"ci: true", b"ci: false", fields)
    with pytest.raises(ValueError, match="existing"):
        check_fields("a.json", b'{"x":1}', b'{"x":2}', fields)
    with pytest.raises(ValueError, match="policy"):
        check_fields("b.json", b'{"x":1}', b'{"x":2}', fields)


RELEASE = {"path": "ci.json", "keys": ["release"], "value": 21}


def test_required_release_is_independent_of_edit_permission(tmp_path):
    check_constraints(tmp_path, [])
    path = tmp_path / "ci.json"
    original, candidate = b'{"release":21}', b'{"release":17}'
    path.write_bytes(original)
    check_constraints(tmp_path, [RELEASE])
    assert check_fields("ci.json", original, candidate, {"ci.json": [["release"]]}) == [["release"]]
    path.write_bytes(candidate)
    with pytest.raises(ValueError, match="constraint 1") as caught:
        check_constraints(tmp_path, [RELEASE])
    assert "17" not in str(caught.value)


def test_nested_constraints_in_multiple_files(tmp_path):
    (tmp_path / "ci.json").write_text('{"release":21,"jdk.name":"main"}')
    (tmp_path / "build.toml").write_text('[ci]\nstrict = true\nmode = "full"\n')
    rules = [RELEASE, {"path": "ci.json", "keys": ["jdk.name"], "value": "main"},
             {"path": "build.toml", "keys": ["ci", "strict"], "value": True},
             {"path": "build.toml", "keys": ["ci", "mode"], "value": "full"}]
    check_constraints(tmp_path, rules)
    (tmp_path / "build.toml").write_text('[ci]\nstrict = true\nmode = "private-value"\n')
    with pytest.raises(ValueError, match="constraint 4") as caught:
        check_constraints(tmp_path, rules)
    assert "private-value" not in str(caught.value)


@pytest.mark.parametrize("required,actual", [(True, 1), (0, False), (21, "21"), (21, 21.0), ("21", 21)])
def test_constraint_requires_exact_type(tmp_path, required, actual):
    (tmp_path / "ci.json").write_text(json.dumps({"release": actual}))
    with pytest.raises(ValueError, match="constraint"):
        check_constraints(tmp_path, [{**RELEASE, "value": required}])


@pytest.mark.parametrize("rules", [
    None, {}, [None], [RELEASE, RELEASE], [RELEASE, {**RELEASE, "value": 17}],
    [{**RELEASE, "unknown": 1}], [{"keys": ["release"], "path": "ci.json"}],
    [{**RELEASE, "value": None}], [{**RELEASE, "value": 21.0}], [{**RELEASE, "value": []}],
    [{**RELEASE, "path": "*.json"}], [{**RELEASE, "path": "../ci.json"}],
    [{**RELEASE, "path": "ci.yaml"}], [{**RELEASE, "keys": [""]}], [{**RELEASE, "keys": [0]}],
])
def test_invalid_constraints(rules):
    with pytest.raises(ValueError):
        validate_constraints(rules)


@pytest.mark.parametrize("source", [None, "{}", '{"release":21,"release":21}', "not JSON", '["release"]'])
def test_missing_or_ambiguous_constraint_is_not_accepted(tmp_path, source):
    if source is not None:
        (tmp_path / "ci.json").write_text(source)
    with pytest.raises(ValueError, match="constraint"):
        check_constraints(tmp_path, [RELEASE])


def test_constraint_requires_a_regular_file_in_the_snapshot(tmp_path):
    (tmp_path / "elsewhere.json").write_text('{"release":21}')
    (tmp_path / "ci.json").symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(ValueError, match="constraint"):
        check_constraints(tmp_path, [RELEASE])
