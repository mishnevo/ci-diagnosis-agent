"""Audit a saved comparison ZIP offline. Never execute project code or alter archived grades."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from ci_agent.localization import validate_localization
from .compare import MODES
from .compare_cases import digest
from .compare_evaluator import answer_key, localization_scores
from .compare_summary import DIMENSIONS, localization_counts


def _read(archive, name):
    # Read individual JSON entries only, never extract or follow a path supplied in a report.
    entry = archive.getinfo(name)
    if entry.file_size > 8 * 1024 * 1024:
        raise ValueError(f"Oversized report: {name}")
    value = json.loads(archive.read(entry))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object: {name}")
    return value


def _packet(archive, case):
    prefix = f'inputs/{case["case"]}'
    packet = _read(archive, prefix + "/start.json")
    if packet["sha"] != case["sha"] or digest(packet) != case["start_sha256"]:
        raise ValueError("Frozen incident packet changed")
    if "stages" not in packet or "files" not in packet:
        # In older comparisons, locations was the union of graph sources and Git paths.
        graph = _read(archive, prefix + "/graph.json")
        if graph["scope"]["sha"] != case["sha"]:
            raise ValueError("Graph belongs to a different revision")
        sources = graph["sources"]
        packet["stages"] = [k for k, s in sources.items() if s["kind"] == "log"]
        packet["files"] = [k for k in packet["locations"] if k not in sources or sources[k]["kind"] == "file"]
    return packet


def audit(path, assessment=None):
    rows = []
    with path.open("rb") as stream, ZipFile(stream) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate ZIP entries")
        manifest = _read(archive, "manifest.json")
        settings = manifest["settings"]
        fingerprint = digest(settings)
        modes, repeats = settings["modes"], settings["repeats"]
        cases = manifest["cases"]
        if (settings["series"] != "development" or settings["version"] not in (1, 2, 3)
                or fingerprint != manifest["settings_sha256"] or not modes or set(modes) - set(MODES)
                or type(repeats) is not int or repeats < 1 or len(modes) != len(set(modes))
                or not cases or len({c["case"] for c in cases}) != len(cases)):
            raise ValueError("Invalid comparison manifest")
        if bool(settings.get("external")) != bool(assessment):
            raise ValueError("Supply --assessment only for external archives and always for those archives")
        private = None
        if assessment:
            from .external_assessment import load_assessments
            private = load_assessments(assessment, [c["case"] for c in cases])
            if digest(private) != _read(archive, "grading.json")["assessment_sha256"]:
                raise ValueError("Different external assessment")
        for case in cases:
            key, sha = case["case"], case["sha"]
            expected = private[key] if private else answer_key(key, sha)
            if expected["sha"] != sha:
                raise ValueError("Reference revision mismatch")
            packet = _packet(archive, case) if not case.get("unavailable") else None
            for mode in modes:
                for repeat in range(1, repeats + 1):
                    name = f"runs/{key}/{mode}/{repeat:03}.json"
                    saved = _read(archive, name)
                    run, proposal = saved["run"], saved["proposal"]
                    if ((run["case"], run["mode"], run["repeat"], run["sha"]) != (key, mode, repeat, sha)
                            or proposal["sha"] != sha or run["settings_sha256"] != fingerprint
                            or run["start_sha256"] != case["start_sha256"]):
                        raise ValueError(f"Inconsistent trial: {name}")
                    row = {k: run[k] for k in ("case", "mode", "repeat", "sha", "localized", "passed")}
                    if run["supported"] and packet and run["localized"] is not None:
                        if run["localized"] is not (proposal.get("location") == expected["location"]):
                            raise ValueError(f"Inconsistent archived localization: {name}")
                        if proposal.get("location") is not None or "localization" in proposal:
                            validate_localization(proposal, packet)
                        scores = localization_scores(expected, proposal, packet)
                        row.update({"localization_" + k: scores[k] for k in DIMENSIONS})
                    rows.append(row)
        stream.seek(0)
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"source_sha256": fingerprint, "runs": len(rows),
            "legacy_matches": sum(r["localized"] is True for r in rows),
            "archived_successes": sum(r["passed"] is True for r in rows),
            "localization": localization_counts(rows), "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--assessment", type=Path, help="private rubric for external cases only")
    parser.add_argument("--out", type=Path, help="new JSON file, stdout by default")
    args = parser.parse_args(argv)
    try:
        data = json.dumps(audit(args.archive, args.assessment), indent=2, ensure_ascii=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                print(data, file=stream)
        else:
            print(data)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
