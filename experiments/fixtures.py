"""Evaluator-owned fault injection. The agent receives only the resulting project and observations."""

import itertools
from pathlib import Path

from ci_agent.observations import read_json, write_json
from ci_agent.trials import fresh_copy


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "src/main/java/study/RefundPolicy.java"
TEMPLATES = {"python-limit": ROOT / "demo", "java-maven": ROOT / "examples/refunds"}
CONFIG_EDITS = {
    "bad-host": ("ci.json", "service_host", "127.0.0.2"),
    "bad-rules": ("ci.json", "rules_path", "target/ci-input/other-rules.xml"),
    "bad-jar": ("ci.json", "artifact_path", "target/refund.jar"),
    "bad-release": ("ci.json", "release", 22),
    "ambiguous": ("contract.json", "inclusive", None),
}
SOURCE_EDITS = {
    "strict-limit": ("policy.py", "return amount <= limit", "return amount < limit"),
    "unbraced-if": (SOURCE, "if (amount < 0) {\n            return 0;\n        }", "if (amount < 0) return 0;"),
    "misspelled-argument": (SOURCE, "Math.min(amount, 100)", "Math.min(amuont, 100)"),
    "missing-cap": (SOURCE, "return Math.min(amount, 100);", "return amount;"),
}


def prepare(case, dest):
    fresh_copy(case["profile"], TEMPLATES[case["profile"]], dest)
    statuses = iter(())
    for fault in case["faults"]:
        if fault in CONFIG_EDITS:
            file, key, value = CONFIG_EDITS[fault]
            path = dest / file
            data = read_json(path)
            if key not in data or data[key] == value:
                raise ValueError(f"Unexpected fixture state: {fault}")
            write_json(path, {**data, key: value})
        elif fault in SOURCE_EDITS:
            name, old, new = SOURCE_EDITS[fault]
            path = dest / name
            source = path.read_text(encoding="utf-8")
            if source.count(old) != 1:
                raise ValueError(f"Cannot inject {fault} at a unique site")
            path.write_text(source.replace(old, new), encoding="utf-8")
        elif fault == "rename-function":
            for name in ("policy.py", "test_policy.py"):
                path = dest / name
                path.write_text(path.read_text(encoding="utf-8").replace("allowed", "is_allowed"), encoding="utf-8")
        elif fault == "one-503":
            statuses = iter([503])
        elif fault == "persistent-503":
            statuses = itertools.repeat(503)
        else:
            raise ValueError(f"Unknown fixture fault: {fault}")
    return statuses
