"""Collect Maven evidence and interpret the supported failure signatures of the refunds profile."""

import hashlib
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .observations import read_json, read_tests


def local_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or Path(name).is_absolute():
        raise ValueError(f"Expected a project-relative path: {name}")
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


@lru_cache(maxsize=1)
def maven_version():
    return subprocess.run(["mvn", "-v"], text=True, capture_output=True, check=True, timeout=30).stdout.strip()


def style_findings(report, project):
    try:
        root = ET.parse(report).getroot()
    except (FileNotFoundError, ET.ParseError):
        return {}
    if root.tag != "checkstyle":
        return {}
    files = {}
    for node in root.findall("file"):
        file = Path(node.attrib["name"]).resolve()
        if file.is_relative_to(project):
            files[file.relative_to(project).as_posix()] = [dict(e.attrib) for e in node.findall("error")]
    return files


def jar_release(path, entry):
    try:
        with ZipFile(path) as jar, jar.open(entry) as stream:
            header = stream.read(8)
        if len(header) == 8 and header[:4] == bytes.fromhex("cafebabe"):
            return int.from_bytes(header[6:8], "big") - 44
    except (OSError, KeyError, BadZipFile):
        pass
    return None


def observe(project, out):
    project = project.resolve()
    cfg, spec = (read_json(project / f) for f in ("ci.json", "contract.json"))
    target = project / "target"
    if target.exists():
        raise ValueError("Maven observation requires a clean working copy")
    start = time.monotonic()
    rules = local_path(project, spec["rules_source"])
    published = local_path(project, spec["published_rules"])
    published.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rules, published)
    rules_input = local_path(project, cfg["rules_path"])
    jar_input = local_path(project, cfg["artifact_path"])
    source_file = local_path(project, spec["source"])
    cmd = ["mvn", "-B", "-ntp", "-Dstyle.color=never", f"-Dcheckstyle.config.location={cfg['rules_path']}",
           f"-Dmaven.compiler.release={cfg['release']}", "verify"]
    try:
        process = subprocess.run(cmd, cwd=project, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=240)
        rc, log = process.returncode, process.stdout
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or b""
        log = (partial.decode(errors="replace") if isinstance(partial, bytes) else partial) + "\nMaven timed out.\n"
        rc = 124
    (out / "maven.log").write_text(log, encoding="utf-8")
    report = target / "checkstyle-result.xml"
    if report.exists():
        shutil.copyfile(report, out / report.name)
    tests = []
    for xml in sorted((target / "surefire-reports").glob("TEST-*.xml")):
        shutil.copyfile(xml, out / xml.name)
        tests.extend(read_tests(xml))
    jars = {p.relative_to(project).as_posix(): jar_release(p, spec["class_entry"]) for p in sorted(target.glob("*.jar"))}
    received = jar_release(jar_input, spec["class_entry"]) if rc == 0 else None
    if rc == 0:
        message = f"Consume {cfg['artifact_path']}: class release {received}; produced {sorted(jars)}\n"
        (out / "artifact.log").write_text(message, encoding="utf-8")
    return {
        "schema": 2, "profile": "java-maven", "contract": spec, "ci": cfg,
        "runtime": {"maven": maven_version(),
                    "offline": bool({"-o", "--offline"}.intersection(os.getenv("MAVEN_ARGS", "").split()))},
        "command": cmd,
        "run": {"repository": os.getenv("GITHUB_REPOSITORY"), "sha": os.getenv("GITHUB_SHA"),
                "id": os.getenv("GITHUB_RUN_ID"), "attempt": os.getenv("GITHUB_RUN_ATTEMPT")},
        "rules": {"source_sha256": digest(rules), "published_sha256": digest(published),
                  "configured_sha256": digest(rules_input), "findings": style_findings(report, project)},
        "artifact": {"produced": jars, "received_release": received, "consumer_ran": rc == 0},
        "source": source_file.read_text(encoding="utf-8"),
        "execution": {"exit_code": rc or int(received != spec["release"]), "maven_exit": rc,
                      "tests": tests, "errors": "\n".join(line for line in log.splitlines() if
                          "[ERROR]" in line or "symbol:" in line)[:16000],
                      "seconds": round(time.monotonic() - start, 3)}
    }


def checks_pass(record):
    spec, rules = record["contract"], record["rules"]
    required = {spec["test_class"] + "::" + name for name in spec["tests"]}
    tests = record["execution"]["tests"]
    return (record["execution"]["exit_code"] == 0 and record["execution"]["maven_exit"] == 0
            and rules["source_sha256"] and rules["source_sha256"] == rules["configured_sha256"] == rules["published_sha256"]
            and spec["source"] in rules["findings"] and not any(rules["findings"].values())
            and bool(required) and len(tests) == len(required) and {t["id"] for t in tests} == required
            and all(t["status"] == "passed" for t in tests)
            and record["ci"]["release"] == spec["release"] == record["artifact"]["received_release"])


def source_edit(file, line, before, after):
    return {"file": file, "line": line, "original": before, "replacement": after}


def java_edit(record):
    spec, rules, execution = record["contract"], record["rules"], record["execution"]
    source = spec["source"]
    lines = record["source"].splitlines()
    findings = rules["findings"].get(source, [])
    if len(findings) == 1 and findings[0].get("source", "").endswith(".NeedBracesCheck"):
        line = int(findings[0]["line"])
        if not 1 <= line <= len(lines):
            return None
        old = lines[line - 1]
        match = re.fullmatch(r"(\s*)(if\s*\([^{}]+\))\s+(return\s+[^;{}]+;)", old)
        if match:
            indent, guard, statement = match.groups()
            return ("Checkstyle указывает строку с if без скобок.", source_edit(source, line, old,
                    f"{indent}{guard} {{\n{indent}    {statement}\n{indent}}}"))
    # javac supplies both the source location and the unresolved variable name.
    diagnostic = re.search(re.escape(source) + r":\[(\d+),\d+\] cannot find symbol\s+(?:\[ERROR\]\s*)?symbol:\s+variable (\w+)",
                           execution["errors"])
    if diagnostic:
        line, name = int(diagnostic[1]), diagnostic[2]
        parameters = re.findall(r"\bint\s+\w+\(int\s+(\w+)\)", record["source"])
        near = get_close_matches(name, parameters, n=2, cutoff=0.7)
        if len(near) == 1 and 1 <= line <= len(lines):
            old = lines[line - 1]
            new, count = re.subn(r"\b" + re.escape(name) + r"\b", near[0], old)
            if count == 1:
                return ("javac указал неизвестную переменную. В сигнатуре метода найден близкий параметр.",
                        source_edit(source, line, old, new))
    tests = execution["tests"]
    required = {spec["test_class"] + "::" + name for name in spec["tests"]}
    failures = [t for t in tests if t["status"] != "passed"]
    cap = spec["refund_cap"]
    if (len(tests) == len(required) and {t["id"] for t in tests} == required and len(failures) == 1
            and failures[0]["status"] == "failure" and f"expected: <{cap}> but was: <{cap + 1}>" in failures[0]["message"]):
        matches = [(i, re.fullmatch(r"(\s*)return (\w+);", s)) for i, s in enumerate(lines, 1)]
        vars_returned = [(i, m) for i, m in matches if m and re.search(r"\bint\s+\w+\(int\s+" + re.escape(m[2]) + r"\)", record["source"])]
        if len(vars_returned) == 1:
            i, m = vars_returned[0]
            return ("JUnit зафиксировал возврат значения выше установленного в контракте предела.",
                    source_edit(source, i, lines[i - 1], f"{m[1]}return Math.min({m[2]}, {cap});"))
    return None


def diagnose(record):
    def result(outcome, category, reason, **action):
        return {"outcome": outcome, "category": category, "reason": reason, "action": action}

    def config(category, key, value, reason):
        return result("repair_ci", category, reason, file="ci.json", key=key, old=cfg[key], new=value)

    cfg, spec, rules = record["ci"], record["contract"], record["rules"]
    execution, artifact = record["execution"], record["artifact"]
    if checks_pass(record):
        return result("healthy", None, "Checkstyle, компиляция, обязательные JUnit-тесты и передача JAR прошли.")
    if execution["maven_exit"] == 1:
        if (cfg["rules_path"] != spec["published_rules"] and rules["configured_sha256"] is None
                and rules["source_sha256"] and rules["published_sha256"] == rules["source_sha256"]
                and f"Could not find resource '{cfg['rules_path']}'" in execution["errors"]):
            return config("C1", "rules_path", spec["published_rules"], "Maven не нашёл правила по адресу потребителя. Этап публикации сохранил исходный файл.")
        if cfg["release"] != spec["release"] and f"release version {cfg['release']} not supported" in execution["errors"]:
            return config("C2", "release", spec["release"], "javac отверг целевую версию, отличную от контракта выпуска.")
        edit = java_edit(record)
        if edit:
            reason, action = edit
            return result("recommend_code", "C5", reason, **action)
    produced = [p for p, release in artifact["produced"].items() if release == spec["release"]]
    if (execution["maven_exit"] == 0 and artifact["received_release"] is None and len(produced) == 1
            and cfg["artifact_path"] != produced[0]):
        return config("C1", "artifact_path", produced[0], "Сборка выпустила JAR с требуемым классом. Потребитель запросил другой путь.")
    return result("insufficient_evidence", None, "Доступные наблюдения не подтверждают поддержанную причину.")
