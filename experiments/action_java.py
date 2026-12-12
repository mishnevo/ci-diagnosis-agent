"""A JDK 21 project whose build mistakenly requests the next Java release."""
import difflib
import json
import shutil
from pathlib import Path

from ci_agent.observations import write_json
from .open_transfer import _git

CHECK = '''\
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from runner import run


class BuildTest(unittest.TestCase):
    def test_compile(self):
        target = str(json.loads(Path("ci.json").read_text())["release"])
        if shutil.which("javac"):
            compiler = ["javac", "-J-Duser.language=en", "--release", target]
        else:
            # Some runtimes include jdk.compiler but omit javac and ct.sym.
            compiler = ["java", "-Duser.language=en", "-m", "jdk.compiler/com.sun.tools.javac.Main",
                        "-source", target, "-target", target]
        process = subprocess.run([*compiler, "-d", ".", "src/App.java"], text=True, capture_output=True)
        if process.returncode:
            if (f"release version {target} not supported" in process.stderr
                    or f"invalid source release: {target}" in process.stderr):
                self.fail(f"Compiler rejected Java target {target}. {process.stderr}")
            self.fail(process.stderr)
        header = Path("App.class").read_bytes()[:8]
        self.assertEqual(header[:4].hex(), "cafebabe")
        self.assertEqual(int.from_bytes(header[6:8], "big"), 65, "Expected Java 21 bytecode")
        print("PASS Java 21 bytecode")


if __name__ == "__main__":
    run(BuildTest)
'''


def prepare(folder: Path, *, record=True):
    project = folder / "project"
    (project / "src").mkdir(parents=True)
    (project / "tests").mkdir()
    (project / "src/App.java").write_text("public class App {}\n")
    (project / "tests/check.py").write_text(CHECK)
    shutil.copyfile(Path(__file__).with_name("open_cases") / "runner.py", project / "tests/runner.py")
    write_json(project / "ci.json", {"release": 21})
    _git(project, "init", "-q", "--initial-branch=main")
    _git(project, "add", "--", "ci.json", "src", "tests")
    _git(project, "commit", "-qm", "Reference revision")
    write_json(project / "ci.json", {"release": 22})
    _git(project, "commit", "-qm", "Prepare revision", "--", "ci.json")

    failure = "Compiler rejected Java target 22"
    write_json(folder / "contract.json", {
        "target": "compile", "editable": ["ci.json"], "protected": ["src/*", "tests/*"],
        "fields": {"ci.json": [["release"]]},
        "response": {"requirement": "Проект должен выпускать байткод Java 21 (major version 65).",
                     "constraints": [{"path": "ci.json", "keys": ["release"], "value": 21}]},
        "checks": [{"name": "compile", "argv": ["python3", "-B", "tests/check.py", "compile"],
                    "success": "PASS Java 21 bytecode", "failure": failure,
                    "junit": {"path": "report.xml", "tests": ["BuildTest#test_compile"]}}],
    })
    if not record:
        return
    original = (project / "ci.json").read_text().splitlines(True)

    def propose(release):
        replacement = (json.dumps({"release": release}, indent=2) + "\n").splitlines(True)
        return {"kind": "propose", "cause": "The configured release exceeds the compiler's supported target.",
                "evidence": [{"id": "E1", "quote": failure}, {"id": "E2", "line": 2}],
                "patch": "".join(difflib.unified_diff(original, replacement, "a/ci.json", "b/ci.json"))}

    write_json(folder / "replay.json", [
        {"kind": "inspect", "tool": "log", "args": {"name": "@original/compile", "find": failure},
         "hypothesis": "The compiler rejected a build option.", "expect": "The unsupported target."},
        {"kind": "inspect", "tool": "file", "args": {"path": "ci.json"},
         "hypothesis": "The build sets the target.", "expect": "A configured Java release."},
        propose(17), propose(21),
    ])
