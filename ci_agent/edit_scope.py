"""Constrain configuration repairs to existing scalar fields in an operator's contract."""
import json
import math
import tomllib
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .check_evidence import _read
from .open_sources import MAX_TEXT, relative


class UnsupportedEdit(ValueError):
    """The verifier has no structural comparison for this file format."""


def validate_fields(fields):
    """Each selector is a sequence of literal keys. Dots do not imply nesting."""
    if not isinstance(fields, dict):
        raise ValueError("Expected a mapping of file names to editable fields")
    for path, selectors in fields.items():
        relative(path)
        if any(c in path for c in "*?[]") or path[1:2] == ":":
            raise ValueError("Field restrictions require an exact repository path")
        if not isinstance(selectors, list) or not 1 <= len(selectors) <= 256:
            raise ValueError("Supply 1–256 editable fields per configuration")
        seen = set()
        for keys in selectors:
            if (not isinstance(keys, list) or not 1 <= len(keys) <= 64
                    or any(not isinstance(k, str) or not k.strip() or len(k) > 512
                           or any(ord(c) < 32 for c in k) for k in keys)):
                raise ValueError("A field selector needs a list of nonempty keys")
            if tuple(keys) in seen:
                raise ValueError("Duplicate editable field selector")
            seen.add(tuple(keys))


def validate_constraints(constraints):
    """Validate exact, typed project requirements independently of editable fields."""
    if not isinstance(constraints, list) or len(constraints) > 256:
        raise ValueError("Expected a list of up to 256 configuration constraints")
    selectors = {}
    for rule in constraints:
        if (not isinstance(rule, dict) or set(rule) != {"path", "keys", "value"}
                or type(rule["value"]) not in (int, str, bool)):
            raise ValueError("Each constraint needs a path, keys and an integer, string or boolean value")
        path = relative(rule["path"])
        if not path.endswith((".json", ".toml")):
            raise ValueError("Configuration constraints require JSON or TOML files")
        selectors.setdefault(path, []).append(rule["keys"])
    validate_fields(selectors)


def check_constraints(root: Path, constraints):
    """Check all requirements on the clean candidate, including files untouched by the patch."""
    validate_constraints(constraints)
    configs = {}
    for index, rule in enumerate(constraints, 1):
        path = rule["path"]
        if path not in configs:
            try:
                configs[path] = _parse(path, _read(root, path, MAX_TEXT))
            except (OSError, ValueError):
                raise ValueError(f"Missing or invalid configuration for constraint {index}") from None
        actual = configs[path]
        for key in rule["keys"]:
            if not isinstance(actual, dict) or key not in actual:
                raise ValueError(f"Missing required configuration field for constraint {index}")
            actual = actual[key]
        if type(actual) is not type(rule["value"]) or actual != rule["value"]:
            raise ValueError(f"Candidate violates project configuration constraint {index}")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _number(text):
    # Avoid rounding two distinct protected values to the same binary float.
    value = Decimal(text)
    if not value.is_finite() or not math.isfinite(float(value)):
        raise ValueError("Non-finite configuration number")
    return value


def _parse(path, data):
    if not isinstance(data, bytes) or len(data) > MAX_TEXT:
        raise ValueError("Invalid or oversized structured configuration")
    try:
        if path.endswith(".json"):
            result = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique,
                                parse_constant=_number, parse_float=_number)
        else:
            result = tomllib.loads(data.decode("utf-8"), parse_float=_number)
        if not isinstance(result, dict):
            raise ValueError
        return result
    except (ValueError, RecursionError, InvalidOperation, OverflowError):
        # Do not expose configuration text or parser diagnostics to the model.
        raise ValueError("Invalid or ambiguous structured configuration") from None


def check_fields(path, before, after, fields):
    """Return changed key paths in contract order, rejecting any unapproved edit."""
    validate_fields(fields)
    if relative(path) not in fields:
        raise ValueError("No field policy for this file")
    if not path.endswith((".json", ".toml")):
        raise UnsupportedEdit("Field-level verification only supports JSON and TOML")

    pending = {tuple(keys) for keys in fields[path]}
    changed = set()

    def compare(old, new, keys):
        if len(keys) > 64 or type(old) is not type(new):
            raise ValueError("Configuration nesting or field type is outside the contract")
        if isinstance(old, dict):
            if old.keys() != new.keys():
                raise ValueError("Adding or removing fields is not allowed")
            for key, value in old.items():
                compare(value, new[key], (*keys, key))
        elif isinstance(old, list):
            if len(old) != len(new):
                raise ValueError("Resizing arrays is not allowed")
            # Indices are integers and can never match paths of literal string keys.
            for index, value in enumerate(old):
                compare(value, new[index], (*keys, index))
        else:
            # Even equal instants can have different configured timezone offsets.
            if isinstance(old, datetime):
                old, new = old.isoformat(), new.isoformat()
            if old != new or (isinstance(old, Decimal) and old.is_signed() != new.is_signed()):
                if keys not in pending:
                    raise ValueError("The patch changes a protected field")
                changed.add(keys)
            pending.discard(keys)

    compare(_parse(path, before), _parse(path, after), ())
    if pending:
        raise ValueError("Editable selectors must designate existing scalar fields")
    if not changed:
        raise ValueError("Patch makes no field change")
    return [keys for keys in fields[path] if tuple(keys) in changed]
