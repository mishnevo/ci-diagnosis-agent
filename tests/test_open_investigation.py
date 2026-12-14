import difflib
import io
import json
import subprocess
import sys
import unittest
import urllib.request
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from zipfile import ZipFile

import pytest

from ci_agent.__main__ import main
from ci_agent.adviser import Adviser, ChatCompletions
from ci_agent.investigation import Budget, Unavailable
from ci_agent.observations import read_json
from ci_agent.open_investigation import Replay, investigate, supported
from ci_agent.open_sources import Evidence, Revision, RunEvidence, archive_text, observe
from ci_agent.open_verify import Contract, apply_patch
from experiments.open_cases.runner import run as run_test
from experiments.open_pilot import git, prepare


@pytest.fixture
def incident(tmp_path):
    prepare(tmp_path, "archive")
    return Revision(tmp_path / "project")


def inspect(tool, **args):
    return {"kind": "inspect", "tool": tool, "args": args, "hypothesis": "Inspect the incident.",
            "expect": "Find evidence distinguishing the possible explanations."}


def test_live_pilot_prepares_only_incident_and_verification_contract(tmp_path):
    prepare(tmp_path, "money", record=False)
    assert {p.name for p in tmp_path.iterdir()} == {"project", "contract.json"}
    tracked = git(tmp_path / "project", "ls-files").splitlines()
    assert tracked == ["release.txt", "src/Refund.java", "tests/check.py", "tests/runner.py"]
    assert set(read_json(tmp_path / "contract.json")) == {"target", "editable", "protected", "checks"}


@pytest.mark.parametrize("outcome", ["skipped", "error", "failure"])
def test_pilot_runner_distinguishes_nonpassing_outcomes(tmp_path, monkeypatch, outcome):
    class ContractTest(unittest.TestCase):
        def test_required(self):
            if outcome == "skipped":
                self.skipTest("Test disabled")
            if outcome == "error":
                raise RuntimeError("Tool missing")
            self.fail("Control defect detected")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["tests/check.py", "required"])
    with pytest.raises(SystemExit) as exc:
        run_test(ContractTest)
    assert exc.value.code
    case = ET.parse("report.xml").find("testcase")
    assert case.attrib == {"classname": "ContractTest", "name": "test_required"}
    assert [element.tag for element in case] == [outcome]


@pytest.mark.parametrize("case,path,target,other,failure,cause", [
    ("archive", "ci/package.toml", "consumer", "existence", "not a gzip file",
     "The packaging stage writes ZIP bytes under the gzip release name."),
    ("money", "src/Refund.java", "ties", "normal", "expected=10.01 actual=10.00",
     "Half-even rounds 10.005 down, but the settlement contract rounds half cents up."),
], ids=["archive", "money"])
def test_investigate_open_default_replay(tmp_path, monkeypatch, case, path, target, other, failure, cause):
    prepare(tmp_path, case)
    project = tmp_path / "project"
    out = tmp_path / "result"
    replay = tmp_path / "replay.json"
    proposal = read_json(replay)[-1]
    head = git(project, "rev-parse", "HEAD").strip()
    reference = git(project, "show", f"HEAD^:{path}")
    contract = read_json(tmp_path / "contract.json")
    assert contract["editable"] == [path]
    if case == "archive":
        assert contract["fields"] == {path: [["format"]]}
    assert contract["checks"][0]["failure"] == failure
    control = contract["checks"][0]["control"]
    mutations = []

    # Keep Git snapshots, patch application and the verifier real. Only the sandboxed
    # commands are simulated here. The open-investigation CI job runs both toolchains.
    def run_check(directory, check, timeout, image, frozen):
        name = check["name"]
        mutated = control["replace"] in (directory / control["path"]).read_text()
        if mutated:
            mutations.append(name)
        failed = name == target and (mutated or (directory / path).read_text() != reference)
        output = (control["failure"] if mutated else failure) if failed else check["success"]
        entry = f"<failure>{output}</failure>" if failed else ""
        (directory / "report.xml").write_text(
            f'<testsuite><testcase classname="ContractTest" name="test_{name}">{entry}</testcase></testsuite>')
        return {"name": name, "state": "failed" if failed else "passed", "exit": int(failed),
                "output": output, "matches_failure": check.get("failure", "") in output}

    monkeypatch.setattr("ci_agent.open_verify.run_check", run_check)
    monkeypatch.setattr(sys, "argv", ["ci_agent", "investigate-open", "--project", str(project),
                                     "--contract", str(tmp_path / "contract.json"),
                                     "--replay", str(replay), "--out", str(out)])
    assert main() == 0
    report = read_json(out / "investigation.json")
    assert report["mode"] == "open" and report["provider"] == report["model"] == "replay"
    assert report["status"] == "verified_repair" and report["context"]["sha"] == head
    assert report["usage"]["model_calls"] == 6 and report["usage"]["probes"] == 5
    assert report["usage"]["verification_runs"] == 1 and report["usage"]["api_calls"] == 0
    assert [(e["tool"], e["observation"]) for e in report["events"][:-1]] == [
        ("log", "E1"), ("file", "E2"), ("changes", "E3"), ("file", "E4"), ("changes", "E5")]
    assert report["events"][-1]["kind"] == "propose"
    assert report["observations"]["E1"]["args"]["name"] == "@original/" + target
    assert failure in report["observations"]["E1"]["text"]
    assert report["diagnosis"] == {"cause": cause, "evidence": proposal["evidence"]}
    assert [citation["id"] for citation in report["diagnosis"]["evidence"]] == ["E1", "E2", "E4", "E5"]
    assert [(c["name"], c["state"]) for c in report["baseline"]["checks"]] == [(target, "failed"), (other, "passed")]
    attempt, = report["attempts"]
    verified = attempt["verification"]
    assert verified["passed"] and verified["changed"] == [path]
    assert verified["conditions"] == {"P": "passed", "J": "passed", "A": "not_applicable", "K": "passed"}
    assert mutations == [target]
    assert control["replace"] not in json.dumps(report["context"])
    assert [(c["name"], c["state"]) for c in verified["checks"]] == [(target, "passed"), (other, "passed")]
    assert (out / "verified.patch").read_text() == attempt["patch"] == proposal["patch"]
    assert git(project, "rev-parse", "HEAD").strip() == head
    assert not git(project, "status", "--porcelain")


def test_numbered_citation_uses_the_displayed_source_line():
    observed = {"E4": {"tool": "log", "text": "18: before\n19: reader failed\n20: "}}
    citation = {"id": "E4", "line": 19}
    reply = {"cause": "Reader failed", "evidence": [citation]}
    assert supported(reply, observed)["evidence"] == [{"id": "E4", "line": 19, "quote": "reader failed"}]
    citation["quote"] = "invented error"
    with pytest.raises(ValueError, match="absent"):
        supported(reply, observed)
    for bad in (1, 20, False, "19"):
        reply["evidence"] = [{"id": "E4", "line": bad}]
        with pytest.raises(ValueError):
            supported(reply, observed)


def test_live_http_protocol_chooses_filename_from_previous_log(incident, tmp_path, monkeypatch):
    # A unique key in the operator-supplied log is found only after the first model turn.
    log = tmp_path / "build.txt"
    log.write_text("look in ci/package.toml\nSECRET=local-api-secret\n")
    calls = []
    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.headers["Authorization"] == "Bearer local-api-secret"
            assert self.path == "/v1/chat/completions"
            request = json.loads(wire["messages"][1]["content"])
            assert "local-api-secret" not in json.dumps(request)
            history = request["history"]
            calls.append(history)
            if not history:
                msg = inspect("log", name=request["incident"]["logs"][0])
            elif len(history) == 1:
                path = history[-1]["text"].split("look in ")[1].splitlines()[0]
                msg = inspect("file", path=path)
            elif len(history) == 2:
                msg = {"kind": "diagnose", "cause": "unseen explanation", "evidence": [{"id": "E2", "quote": "invented"}]}
            else:
                assert "absent" in history[-1]["feedback"]
                msg = {"kind": "diagnose", "cause": "An arbitrary diagnosis grounded in the incident setting.",
                       "evidence": [{"id": "E2", "quote": 'format = "zip"'}]}
            packet = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(msg)}}],
                                 "usage": {"total_tokens": 60}}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(packet)

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        monkeypatch.setenv("CI_AGENT_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("CI_AGENT_MODEL", "fixture")
        monkeypatch.setenv("CI_AGENT_API_KEY", "local-api-secret")
        try:
            cmd = [sys.executable, "-m", "ci_agent", "investigate-open", "--project", str(incident.root),
                   "--log", str(log), "--out", str(tmp_path / "out")]
            subprocess.run(cmd, check=True, capture_output=True, timeout=20)
        finally:
            server.shutdown()
            t.join()
    report = read_json(tmp_path / "out/investigation.json")
    assert len(calls) == 4 and report["provider"] == "chat-completions"
    assert report["status"] == "diagnosis_only" and report["usage"]["charged_tokens"] == 240
    assert report["observations"]["E1"]["text"].endswith("SECRET=[redacted]")
    assert not (tmp_path / "out/verified.patch").exists()


def test_snapshot_and_patch_scope(incident, tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (incident.root / "ci/package.toml").write_text("dirty working tree")
    (incident.root / "untracked.txt").write_text("outside the incident")
    incident.snapshot(snapshot)
    assert 'format = "zip"' in (snapshot / "ci/package.toml").read_text()
    assert not (snapshot / "untracked.txt").exists()
    contract = Contract(tmp_path / "contract.json")
    contract.editable = ["*"]
    target = "tests/check.py"
    original = (snapshot / target).read_text()
    patch = "".join(difflib.unified_diff(original.splitlines(True), ["print('PASS')\n"],
                                         fromfile="a/"+target, tofile="b/"+target))
    with pytest.raises(ValueError, match="protected"):
        apply_patch(snapshot, patch, contract, incident)
    assert (snapshot / target).read_text() == original
    with pytest.raises(ValueError):
        observe(incident, Evidence(), "file", {"path": "../secret"})
    (incident.root / "shortcut").symlink_to(tmp_path.parent)
    git(incident.root, "add", "shortcut")
    git(incident.root, "commit", "-qm", "symbolic link")
    with pytest.raises(ValueError, match="symlinks"):
        Revision(incident.root).snapshot(tmp_path / "other")


@pytest.mark.parametrize("second,status", [
    ('{"kind":"stop","reason":"Missing source"}', "insufficient_evidence"),
    ("bad JSON", "invalid_response"),
])
def test_invalid_completion_gets_one_retry_with_accounted_usage(incident, monkeypatch, second, status):
    turns = iter(["    ", second])
    histories = []

    def respond(self, request, timeout):
        messages = json.loads(request.data)["messages"]
        histories.append(json.loads(messages[-1]["content"])["history"])
        message = {"content": next(turns)}
        return io.BytesIO(json.dumps({"choices": [{"message": message}], "usage": {"total_tokens": 24}}).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", respond)
    provider = ChatCompletions("https://api.deepseek.com", "deepseek-flash")
    report = investigate(incident, Evidence(), Adviser(provider), Budget(max_model_calls=5, max_tokens=20000))
    assert report["status"] == status and report["usage"]["charged_tokens"] == 48
    assert len(histories) == 2 and histories[0] == [] and histories[1][0]["feedback"]
    assert report["events"][0]["status"] == "invalid_response"
    assert report["usage"]["probes"] == report["usage"]["verification_runs"] == 0


def test_repair_goal_can_ask_once_for_patch_after_diagnosis(incident, tmp_path):
    class Check:
        contract = Contract(tmp_path / "contract.json")

        def run(self, patch, budget):
            return {"passed": patch is not None, "checks": [
                {"name": "consumer", "state": "passed" if patch else "failed",
                 "output": "not a gzip file", "matches_failure": True}]}

    turns = read_json(tmp_path / "replay.json")
    diagnosis = {**turns[-1], "kind": "diagnose"}
    del diagnosis["patch"]
    for following, expected in [(turns[-1], "verified_repair"), (diagnosis, "diagnosis_only")]:
        responses = Replay([*turns[:-1], diagnosis, following])
        report = investigate(incident, Evidence(), Adviser(responses),
                             Budget(max_model_calls=10, max_tokens=120000), Check())
        assert report["context"]["objective"] == "repair"
        assert report["status"] == expected and report["usage"]["model_calls"] == 7
        assert "propose" in report["events"][-2]["feedback"]


def test_unknowns_budgets_and_abstention(incident, tmp_path):
    turns = [inspect("file", path="never-existed"), inspect("file", path="never-existed"),
             {"kind": "stop", "reason": "No trustworthy observation in the selected revision."}]
    def run(limit):
        return investigate(incident, Evidence(), Adviser(Replay(turns)), Budget(max_tokens=60000, max_model_calls=limit))
    report = run(3)
    assert report["status"] == "insufficient_evidence" and not report["observations"] and not report["diagnosis"]
    assert report["usage"]["probes"] == 1 and "already attempted" in report["events"][1]["feedback"]
    assert run(1)["status"] == "budget_exhausted"


def test_failed_or_healthy_candidates_never_marked_verified(incident, tmp_path):
    replay = read_json(tmp_path / "replay.json")
    good = replay[-1]
    wrong = {**good, "patch": good["patch"].replace('+format = "gztar"', '+format = "tar"')}
    assert wrong["patch"] != good["patch"]
    # Exercise the decision loop independently of the host's available isolation backend.
    class Check:
        contract = Contract(tmp_path / "contract.json")
        calls = []
        def run(self, patch, budget):
            self.calls.append(patch)
            ok = patch == good["patch"]
            return {"passed": ok, "checks": [{"name": "consumer", "state": "passed" if ok else "failed",
                    "output": "not a gzip file" if patch is None else "still unreadable", "matches_failure": True}]}
    checker = Check()
    turns = [*replay[:-1], wrong, inspect("log", name="@candidate1/consumer"), good]
    result = investigate(incident, Evidence(), Adviser(Replay(turns)), Budget(max_model_calls=12, max_tokens=180000), checker)
    assert result["status"] == "verified_repair" and result["attempts"][0]["verification"]["passed"] is False
    assert result["observations"]["E6"]["text"].endswith("still unreadable")
    assert checker.calls == [None, wrong["patch"], good["patch"]]
    def passed(patch, budget):
        return {"checks": [{"name": "consumer", "state": "passed", "output": "already green", "matches_failure": False}]}
    checker.run = passed
    healthy = investigate(incident, Evidence(), Adviser(Replay([])), Budget(), checker)
    assert healthy["status"] == "not_reproduced" and healthy["usage"]["model_calls"] == 0


def test_run_evidence_is_bound_to_sha_attempt_and_reads_ordinary_logs_and_xml(incident):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr("reports/tests.xml", '<failure message="an arbitrary error"/>')
    payload = buf.getvalue()
    class API:
        def metadata(self, path):
            attempt = 1 if path.endswith("attempts/1") else 2
            return {"id": 9, "run_attempt": attempt, "head_sha": incident.sha, "repository": {"full_name": "a/b"},
                    "run_started_at": f"2026-11-2{attempt}T09:00:00Z"}
        def listing(self, path, key):
            if key == "jobs":
                return [{"id": 5, "run_id": 9, "run_attempt": 1, "head_sha": incident.sha,
                         "name": "any tool", "steps": [{"name": "run", "conclusion": "failure"}]}]
            return [{"id": i, "name": "reports", "created_at": f"2026-11-2{i}T10:00:00Z"} for i in (1, 2)]
        def get(self, path):
            return b"phase started\narbitrary compiler message\n" if path == "jobs/5/logs" else payload
    with pytest.raises(Unavailable, match="revision"):
        RunEvidence(API(), "a/b", 9, 1, "wrong")
    source = RunEvidence(API(), "a/b", 9, 1, incident.sha)
    assert source.context["logs"][0]["failed_steps"] == ["run"]
    assert "compiler message" in observe(incident, source, "log", {"name":"5","find":"compiler"})
    assert source.names() == ["1 reports"]
    assert "tests.xml" in observe(incident, source, "artifact", {"name":"1"})
    assert "arbitrary error" in observe(incident, source, "artifact", {"name":"1","member":"reports/tests.xml"})
    with pytest.raises(ValueError):
        source.archive("2")
    with pytest.raises(ValueError):
        archive_text(b"invalid ZIP", None)
