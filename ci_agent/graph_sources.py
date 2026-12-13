"""Read a plan's typed facts from the incident catalogue, without using excerpts."""

import hashlib
import io
import json
import re
import stat
import subprocess
import tomllib
import zlib
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from .investigation import Unavailable
from .open_sources import MAX_BLOB, MAX_TEXT, relative
from .selection import Fact


class _Unknown(Exception):
    """Only these locally written reasons may reach the model."""


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _Unknown("Ambiguous JSON with duplicate keys")
    return result


def _invalid_constant(_):
    raise _Unknown("Invalid JSON number")


def _json(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid_constant)


def _inventory(data, stage):
    # A GitHub job can print records for several stages. Only a complete, unique
    # line for the selected stage counts, even when the requested item is absent.
    prefix = r"^(?:\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z[ \t]+)?CI-TRANSFER[ \t]+"
    pattern = prefix + re.escape(stage) + r"(?=[ \t\r]|$)(.*)$"
    rows = re.finditer(pattern, data.decode("utf-8-sig"), re.MULTILINE)
    row = next(rows, None)
    if row is None or next(rows, None) is not None:
        raise _Unknown("Missing or ambiguous CI-TRANSFER stage record")
    record = _json(row[1])
    if (not isinstance(record, dict) or set(record) - {"inventory", "requested", "status", "complete"}
            or record.get("complete", True) is not True or not isinstance(record.get("inventory"), dict)):
        raise _Unknown("Incomplete CI-TRANSFER inventory")
    items = record["inventory"]
    for name, digest in items.items():
        relative(name)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise _Unknown("Incomplete inventory SHA-256 digests")
    return items


def _archive(data):
    """Hash a bounded ZIP in memory and reject ambiguous or damaged inventories."""
    with ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 10000 or sum(e.file_size for e in entries) > 4 * MAX_BLOB:
            raise _Unknown("ZIP inventory exceeds limits")
        items, seen = {}, set()
        for entry in entries:
            name = relative(entry.filename.removesuffix("/"))
            if name in seen or entry.orig_filename != entry.filename:
                raise _Unknown("Ambiguous ZIP entry")
            seen.add(name)
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if entry.is_dir() and not entry.file_size and mode in (0, stat.S_IFDIR):
                continue
            if (entry.is_dir() or mode not in (0, stat.S_IFREG) or entry.file_size > MAX_BLOB
                    or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or entry.flag_bits & 1):
                raise _Unknown("Unsupported or oversized ZIP entry")
            with archive.open(entry) as stream:
                payload = stream.read(MAX_BLOB + 1)
            if len(payload) != entry.file_size:
                raise _Unknown("Incomplete ZIP entry")
            items[name] = hashlib.sha256(payload).hexdigest()
        return items


def _setting(config, path):
    for key in path.split("."):
        if not key or not isinstance(config, dict) or key not in config:
            raise _Unknown("Setting missing from configuration")
        config = config[key]
    if not isinstance(config, str):
        raise _Unknown("Expected a string setting")
    return config


def _cached(cache, key, load):
    """Remember failures as well as successes, without retaining exception traces."""
    if key not in cache:
        try:
            cache[key] = load(), None
        except _Unknown as exc:
            cache[key] = None, str(exc)
    data, reason = cache[key]
    if reason:
        raise _Unknown(reason)
    return data


class FactReader:
    def __init__(self, revision, evidence, sources, logs):
        self.revision, self.evidence = revision, evidence
        self.sources, self.logs = sources, logs
        inventories = getattr(evidence, "inventories", None)
        self._inventories = inventories if isinstance(inventories, dict) else {}
        self._data, self._parsed = {}, {}

    def _fetch(self, kind, name):
        try:
            if kind == "file":
                data = self.revision.file(relative(name))
            elif kind == "artifact" and name in self._inventories:
                data = self.evidence.read(self._inventories[name])
            elif kind == "artifact":
                data = self.evidence.archive(name)
            elif name.startswith("@"):
                data = self.logs[name]
            else:
                data = self.evidence.log(name)
            if isinstance(data, str):
                data = data.encode("utf-8")
            if not isinstance(data, bytes) or len(data) > (MAX_TEXT if kind == "file" else MAX_BLOB):
                raise _Unknown("Invalid or oversized source")
            return data
        except (Unavailable, ValueError, OSError, RuntimeError, subprocess.SubprocessError, KeyError) as exc:
            if isinstance(exc, Unavailable) and "budget exhausted" in str(exc):
                raise _Unknown("API budget exhausted") from exc
            raise _Unknown(f"Unable to read {kind} for this incident") from exc

    def _parse(self, spec):
        kind = spec["kind"]
        name = spec["path" if kind == "file" else "name"]
        if kind == "junit" and ("sha256" not in spec or name.startswith("@")):
            raise _Unknown("Expected a pinned local JUnit report")
        data = _cached(self._data, (kind, name), lambda: self._fetch(kind, name))
        if kind != "file" and "sha256" in spec and hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise _Unknown("Source SHA-256 mismatch")
        try:
            if kind == "signal":
                return data.decode("utf-8-sig")
            if kind == "log":
                return _inventory(data, spec["stage"])
            if kind == "artifact":
                if name in self._inventories:
                    return _json(data)
                return _archive(data)
            if kind == "junit":
                from .check_evidence import _parse_report
                results, _ = _parse_report(data)
                return results
            if name.endswith(".json"):
                return _json(data.decode("utf-8-sig"))
            if name.endswith(".toml"):
                return tomllib.loads(data.decode("utf-8"))
            raise _Unknown("Expected JSON or TOML configuration")
        except (ValueError, RuntimeError, BadZipFile, OSError, EOFError, zlib.error, ElementTree.ParseError) as exc:
            raise _Unknown(f"Invalid or incomplete {kind} data") from exc

    def _source(self, alias, kinds):
        spec = self.sources.get(alias)
        if not spec or spec.get("kind") not in kinds:
            raise _Unknown("Missing or incompatible incident source")
        # A future verification may add this log. Never fall back to an attached
        # incident log that happens to have the same name.
        if spec["kind"] == "log" and spec["name"].startswith("@") and spec["name"] not in self.logs:
            raise _Unknown("Verification log not available yet")
        return _cached(self._parsed, alias, lambda: self._parse(spec))

    def read(self, operation):
        """Evaluate one catalogue operation. Never echo a setting, raw log or backend error."""
        ref = alias = operation.get("source", "")
        try:
            op, item = operation["op"], operation["item"]
            if op == "equals":
                value = _setting(self._source(alias, ("file",)), operation["path"])
                match = value == item
                detail = "Setting matches contract" if match else "Setting differs from contract"
            elif op == "mentions":
                spec = self.sources[alias]
                if spec["kind"] != "log" or item not in spec.get("signals", []):
                    raise _Unknown("Undeclared log signal")
                text = _cached(self._parsed, ("signal", alias), lambda: self._parse({**spec, "kind": "signal"}))
                match = item in text
                detail = "Literal found in the job log" if match else "Literal absent from the job log"
            elif op == "contains":
                match = relative(item) in self._source(alias, ("log", "artifact"))
                detail = "Present in complete inventory" if match else "Absent from complete inventory"
            elif op == "passed":
                if item not in self.sources[alias]["tests"]:
                    raise _Unknown("Undeclared JUnit test")
                result = self._source(alias, ("junit",)).get(item)
                if result not in ("passed", "failure", "error"):
                    raise _Unknown("JUnit test missing or skipped")
                match = result == "passed"
                detail = "JUnit test passed" if match else "JUnit test reported a failure or error"
            elif op == "same_bytes":
                relative(item)
                other = operation["other"]
                ref = f"{alias} + {other}"
                if alias == other or other not in self.sources:
                    raise _Unknown("Two distinct incident sources required")
                digests = []
                for source in (alias, other):
                    inventory = self._source(source, ("log", "artifact"))
                    if item not in inventory:
                        raise _Unknown("Both copies are required for SHA-256 comparison")
                    digests.append(inventory[item])
                match = digests[0] == digests[1]
                detail = "SHA-256 digests match" if match else "SHA-256 digests differ"
            else:
                raise _Unknown("Unsupported operation")
            return Fact("yes" if match else "no", ref, detail)
        except _Unknown as exc:
            return Fact(None, ref, str(exc))
        except (ValueError, KeyError, TypeError):
            return Fact(None, ref, "Invalid source or selector")
