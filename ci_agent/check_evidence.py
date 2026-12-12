"""Independent, bounded evidence for executed tests and produced archives."""
import hashlib
import os
import re
import stat
import zlib
from collections import Counter
from contextlib import ExitStack
from xml.etree import ElementTree
from zipfile import BadZipFile

from .graph_sources import _Unknown, _archive
from .open_sources import MAX_BLOB, MAX_TEXT, clean, relative


def validate_evidence(check):
    paths = []
    for key, items in (("junit", "tests"), ("artifact", "members")):
        if key not in check:
            continue
        spec = check[key]
        fields = {"path", items} if key == "junit" else {"path", items, "sha256"}
        if not isinstance(spec, dict) or set(spec) != fields:
            raise ValueError(f"Invalid {key} evidence declaration")
        path = relative(spec["path"])
        if path[1:2] == ":" or not path.isprintable():
            raise ValueError("Expected relative evidence path")
        paths.append(path)
        names = spec[items]
        if (not isinstance(names, list) or not 1 <= len(names) <= 1024
                or any(not isinstance(n, str) or not n.isprintable() or n != n.strip() for n in names)
                or len(set(names)) != len(names)):
            raise ValueError(f"Expected a nonempty bounded list of distinct {items}")
        if key == "junit":
            if any(len(n) > 512 or not re.fullmatch(r"[^#]+#[^#]+", n) for n in names):
                raise ValueError("Expected required test IDs in Class#name form")
        else:
            for name in names:
                relative(name)
            if not isinstance(spec["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", spec["sha256"]):
                raise ValueError("Expected external artifact SHA-256")
    if len(set(paths)) != len(paths):
        raise ValueError("Evidence files must be distinct")


def _read(workspace, path, limit):
    # Stay below the workspace even when a check creates a link in a parent directory.
    parts = relative(path).split("/")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = None
        for directory in (workspace, *parts[:-1]):
            parent = os.open(directory, flags | os.O_DIRECTORY, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=parent)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("Expected a bounded regular evidence file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError("Incomplete evidence")
        return data


def _case_result(case):
    outcomes = [child.tag for child in case if child.tag not in {"system-out", "system-err", "properties"}]
    if len(outcomes) > 1 or (outcomes and outcomes[0] not in {"failure", "error", "skipped"}):
        raise ValueError("Unrecognised or ambiguous test result")
    status = case.get("status", "run").lower()
    result = case.get("result", "completed").lower()
    if (status in {"notrun", "skipped", "disabled", "ignored"} or result in {"skipped", "suppressed"}
            or case.get("executed", "true").lower() != "true" or case.get("disabled", "false").lower() != "false"
            or case.get("skipped", "false").lower() != "false"):
        return "skipped"
    if outcomes:
        if status in {"passed", "success"} or result in {"passed", "success"}:
            raise ValueError("Contradictory test status")
        return outcomes[0]
    if status not in {"run", "passed", "success"} or result not in {"completed", "passed", "success"}:
        raise ValueError("Unknown test status")
    return "passed"


def _counts(node, results):
    counts = Counter(results)
    if node.get("disabled", "0") != "0":
        raise ValueError("Disabled tests are not covered by this JUnit profile")
    for attr, expected in (("tests", sum(counts.values())), ("failures", counts["failure"]),
                           ("errors", counts["error"]), ("skipped", counts["skipped"])):
        if attr in node.attrib and node.get(attr) != str(expected):
            raise ValueError("JUnit totals do not match test cases")


def _report(workspace, junit):
    return _parse_report(_read(workspace, junit["path"], MAX_TEXT))


def _parse_report(data: bytes):
    """Use the same bounded JUnit profile for attached and freshly produced reports."""
    if len(data) > MAX_TEXT:
        raise ValueError("Oversized JUnit report")
    text = data.decode("utf-8-sig")
    if "<!DOCTYPE" in text or "\x00" in text:
        raise ValueError("Unexpected XML declaration")
    root = ElementTree.fromstring(text)
    suites = list(root) if root.tag == "testsuites" else [root]
    results, messages = {}, {}
    for suite in suites:
        if suite.tag != "testsuite":
            raise ValueError("Expected JUnit test suite")
        current = {}
        for case in suite:
            if case.tag in {"properties", "system-out", "system-err"}:
                continue
            cls, name = case.get("classname"), case.get("name")
            if case.tag != "testcase" or not cls or not name or "#" in cls or "#" in name:
                raise ValueError("Incomplete test ID")
            key = f"{cls}#{name}"
            if key in current or key in results:
                raise ValueError("Ambiguous test ID")
            current[key] = _case_result(case)
            if current[key] in {"failure", "error"}:
                node = case.find(current[key])
                messages[key] = (node.get("message", ""), node.text or "")
        _counts(suite, current.values())
        results.update(current)
    if root.tag == "testsuites":
        _counts(root, results.values())
    return results, messages


def _result(state, detail):
    return {"state": state, "detail": detail}


def _junit(workspace, junit, test=None, marker=None):
    try:
        cases, messages = _report(workspace, junit)
    except (OSError, ValueError, ElementTree.ParseError):
        return _result("unknown", "Missing, incomplete or ambiguous JUnit report")
    if marker is not None:
        # A control needs a specific assertion. Baseline incidents can also
        # surface as exceptions in one of the designated tests.
        for key in junit["tests"]:
            if test is not None and (key != test or cases.get(key) != "failure"):
                continue
            if any(marker in text for text in messages.get(key, ())):
                return {**_result("passed", "Required test recorded the expected failure"), "test": key}
        return _result("failed", "Required test did not report the expected failure")
    if not set(junit["tests"]) <= cases.keys():
        return _result("failed", "Required test absent from JUnit report")
    if any(cases[t] != "passed" for t in junit["tests"]) or {"error", "failure"}.intersection(cases.values()):
        return _result("failed", "Required test skipped or JUnit report contains an error or failure")
    return _result("passed", "All required tests executed and passed")


def changed_failure(workspace, check, console):
    """Only a concrete new assertion in the retry report and console opens a second diagnosis."""
    try:
        cases, messages = _report(workspace, check["junit"])
    except (OSError, ValueError, ElementTree.ParseError):
        return _result("unknown", "Retry test report unavailable or incomplete")
    if any(check["failure"] in text for pair in messages.values() for text in pair):
        return _result("failed", "The original error is still present in the retry report")
    for key in check["junit"]["tests"]:
        if cases.get(key) != "failure":
            continue
        message, trace = messages[key]
        # A Python assertion usually ends with 'AssertionError: <message>'.
        for value in (message, trace):
            if not value.strip():
                continue
            signature = clean(value.strip().splitlines()[-1].removeprefix("AssertionError: ").strip())
            if (signature and len(signature) <= 480 and "[redacted]" not in signature
                    and any(signature in line for line in console.splitlines())):
                return {**_result("passed", "New assertion corroborated by the retry log"),
                        "test": key, "signature": signature}
    return _result("unknown", "No distinct failed assertion corroborated by retry log and JUnit")


def _artifact(workspace, artifact):
    try:
        data = _read(workspace, artifact["path"], MAX_BLOB)
    except (OSError, ValueError):
        return _result("unknown", "Missing, unreadable or oversized artifact")
    if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
        return _result("failed", "Artifact SHA-256 differs from the external reference")
    try:
        inventory = _archive(data)
    except (_Unknown, ValueError, RuntimeError, BadZipFile, OSError, EOFError, zlib.error):
        return _result("failed", "Invalid, ambiguous or unsupported ZIP/JAR")
    empty = hashlib.sha256(b"").hexdigest()
    if any(inventory.get(member, empty) == empty for member in artifact["members"]):
        return _result("failed", "Missing or empty required archive member")
    return _result("passed", "Artifact SHA-256 and required ZIP/JAR contents verified")


def collect_evidence(workspace, check):
    """The verifier starts each check without its declared outputs."""
    result = {}
    if "junit" in check:
        result["J"] = _junit(workspace, check["junit"])
    if "artifact" in check:
        result["A"] = _artifact(workspace, check["artifact"])
    return result


def collect_failure(workspace, junit, test, marker=""):
    """Bind the failure to its test instead of trusting unrelated console output."""
    return _junit(workspace, junit, test, marker)
