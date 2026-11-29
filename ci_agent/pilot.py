"""Run the pilot and verify a proposed CI edit in a separate project copy."""

import shutil
import tempfile
from pathlib import Path

from .diagnosis import as_patch, decide, passes_contract
from .observations import PROTECTED, observe, protected_hashes, read_json, write_json


def verify_ci(project, action, original, output):
    protected = original["protected_before"]
    if (action.get("file"), action.get("key")) != ("demo/ci.json", "service_host"):
        raise ValueError("The pilot only permits editing ci.json/service_host")
    if action["old"] != original["ci"]["service_host"] or action["new"] != original["service"]["advertised_host"]:
        raise ValueError("The proposed CI change disagrees with the observed endpoints")
    with tempfile.TemporaryDirectory(prefix="ci-candidate-") as scratch:
        copy = Path(scratch) / "demo"
        copy.mkdir()
        for name in (*PROTECTED, "ci.json"):
            shutil.copyfile(project / name, copy / name)
        config_path = copy / "ci.json"
        if protected_hashes(copy) != protected or read_json(config_path) != original["ci"]:
            raise ValueError("The project changed since the failing run")
        old_text = config_path.read_text(encoding="utf-8")
        expected = {**original["ci"], "service_host": action["new"]}
        write_json(config_path, expected)
        candidate_dir = output / "candidate"
        candidate = observe(copy, candidate_dir)
        write_json(candidate_dir / "observations.json", candidate)
        (output / "repair.patch").write_text(as_patch(old_text, config_path.read_text(encoding="utf-8"), "ci.json"),
                                               encoding="utf-8")
        checks = {
            "only_allowed_config_change": read_json(config_path) == expected,
            "protected_files_unchanged": protected == candidate["protected_before"] == candidate["protected_after"],
            "mandatory_tests_and_responses": passes_contract(candidate),
        }
        return {"confirmed": all(checks.values()), "checks": checks,
                "candidate_exit_code": candidate["execution"]["exit_code"],
                "candidate_outcome": decide(candidate)["outcome"]}


def summary(evidence, decision, verification):
    tests = evidence["execution"]["tests"]
    passed = sum(t["status"] == "passed" for t in tests)
    lines = ["## Диагностика CI", "", f"Исход: **{decision['outcome']}**.",
             f"Исходный pytest: код {evidence['execution']['exit_code']}, прошли {passed} из {len(tests)}.",
             "", decision["reason"]]
    action = decision["action"]
    if decision["outcome"] == "repair_ci":
        lines += ["", f"Временная копия: `{action['file']}`, `{action['key']}`: "
                  f"`{action['old']}` → `{action['new']}`.",
                  f"Независимая проверка: **{'прошла' if verification['confirmed'] else 'не прошла'}**."]
        if not verification["confirmed"]:
            lines.append(f"Исход повторной диагностики: `{verification['candidate_outcome']}`.")
    elif decision["outcome"] == "recommend_code":
        lines += ["", f"Рекомендация для разработчика: `{action['file']}:{action['line']}`, "
                  f"`{action['original']}` → `{action['replacement']}`.",
                  f"Проверка: {action['check']['amounts']} → {action['check']['expected']}."]
    elif decision["outcome"] == "clarify_requirement":
        lines += ["", action["question"]]
    return "\n".join(lines) + "\n"


def run_pilot(project, results):
    results.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=results))
    evidence = observe(project, output)
    write_json(output / "evidence.json", evidence)
    decision = decide(evidence)
    write_json(output / "diagnosis.json", decision)
    verification = None
    if decision["outcome"] == "repair_ci":
        verification = verify_ci(project, decision["action"], evidence, output)
        write_json(output / "verification.json", verification)
    elif decision["outcome"] == "recommend_code":
        (output / "recommendation.patch").write_text(decision["action"]["patch"], encoding="utf-8")
    report = summary(evidence, decision, verification)
    (output / "summary.md").write_text(report, encoding="utf-8")
    return evidence, decision, verification, output
