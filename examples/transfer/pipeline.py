"""A resource JAR passes through build, publication and consumption. No agent dependency."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo


def filename(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("Expected a plain filename")
    return value


def inventory(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def stage(operation, project, work):
    config = json.loads((project / "ci.json").read_text())
    spec = json.loads((project / "contract.json").read_text())
    resource = filename(spec["resource"])
    payload = (project / resource).read_bytes()
    produced, published, received = (work / part for part in ("produced", "published", "received"))
    if operation == "produce":
        produced.mkdir(parents=True)
        with ZipFile(produced / filename(config["build_name"]), "w") as jar:
            for name, value in [("META-INF/MANIFEST.MF", b"Manifest-Version: 1.0\r\n\r\n"), (resource, payload)]:
                jar.writestr(ZipInfo(name), value, compress_type=ZIP_DEFLATED)
        return {"inventory": inventory(produced)}
    if operation == "publish":
        published.mkdir(parents=True)
        item = produced / filename(config["publish_name"])
        if item.is_file():
            shutil.copyfile(item, published / item.name)
        (published / "BUILD-INFO.txt").write_text("resource bundle\n")
        return {"inventory": inventory(published)}
    if operation == "receive":
        shutil.copytree(published, received)
        return {"inventory": inventory(received)}
    if operation != "consume":
        raise ValueError("Unknown pipeline stage")
    requested = filename(config["consume_name"])
    items = inventory(received)
    status = "missing"
    if requested in items:
        try:
            with ZipFile(received / requested) as jar:
                status = "passed" if jar.read(resource) == payload else "invalid"
        except (BadZipFile, KeyError):
            status = "invalid"
    return {"inventory": items, "requested": requested, "status": status}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("produce", "publish", "receive", "consume"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    record = stage(args.stage, args.project, args.work)
    print("CI-TRANSFER " + args.stage + " " + json.dumps(record, separators=(",", ":")))
    if record.get("status") == "missing":
        print("JAR not found")
    raise SystemExit(int(record.get("status", "passed") != "passed"))
