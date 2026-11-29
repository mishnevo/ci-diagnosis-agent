"""Collect evidence from the local HTTP fixture and an actual pytest process."""

import hashlib
import ipaddress
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Thread


PROTECTED = ("policy.py", "test_policy.py", "contract.json")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, record):
    Path(path).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def protected_hashes(project):
    return {name: hashlib.sha256((project / name).read_bytes()).hexdigest() for name in PROTECTED}


@contextmanager
def limit_service(value, status_sequence=()):
    requests = []
    statuses = []
    pending = iter(status_sequence)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/limit":
                self.send_error(404)
                return
            status = next(pending, 200)
            statuses.append(status)
            if status != 200:
                self.send_error(status)
                return
            requests.append(value)
            body = str(value).encode("ascii")
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        worker.start()
        try:
            yield server.server_address, requests, statuses
        finally:
            server.shutdown()
            worker.join()


def probe(host, port):
    connection = HTTPConnection(host, port, timeout=2)
    try:
        connection.request("GET", "/limit")
        response = connection.getresponse()
        return {"status": response.status, "body": response.read(256).decode("ascii", "replace")}
    except OSError as error:
        return {"error": type(error).__name__}
    finally:
        connection.close()


def read_tests(report):
    if not report.exists():
        return []
    try:
        document = ET.parse(report)
    except ET.ParseError:
        return []
    records = []
    for case in document.iter("testcase"):
        test_id = f"{case.get('classname')}::{case.get('name')}"
        detail = next((child for child in case if child.tag in {"failure", "error", "skipped"}), None)
        if detail is None:
            records.append({"id": test_id, "status": "passed", "message": ""})
        else:
            message = (detail.get("message", "") + "\n" + (detail.text or "")).strip()
            records.append({"id": test_id, "status": detail.tag, "message": message[:12000]})
    return records


def observe(project, output, *, status_sequence=(), timeout=45):
    project = project.resolve()
    output.mkdir(parents=True, exist_ok=True)
    contract = read_json(project / "contract.json")
    config = read_json(project / "ci.json")
    host = config["service_host"]
    if not isinstance(host, str) or not ipaddress.IPv4Address(host).is_loopback:
        raise ValueError("The pilot service_host must be an IPv4 loopback address")
    report = (output / "tests.xml").resolve()
    command = [sys.executable, "-m", "pytest", "-q", "--tb=short", "--rootdir=.",
               "-p", "no:cacheprovider", "-o", "junit_family=xunit2", f"--junitxml={report}", "test_policy.py"]
    before = protected_hashes(project)
    started = time.monotonic()
    with limit_service(contract["limit"], status_sequence) as ((live_host, port), requests, statuses):
        env = {**os.environ, "LIMIT_SERVICE": f"{host}:{port}", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
               "PYTEST_ADDOPTS": "", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            process = subprocess.run(command, cwd=project, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, timeout=timeout)
            exit_code, log = process.returncode, process.stdout
        except subprocess.TimeoutExpired as error:
            captured = error.stdout or b""
            if isinstance(captured, bytes):
                captured = captured.decode("utf-8", "replace")
            exit_code, log = 124, captured + f"\nTest process timed out after {timeout:g} s.\n"
        test_responses = requests.copy()
        test_statuses = statuses.copy()
        expected_probe = probe(live_host, port)
        configured_probe = probe(host, port)
    (output / "pytest.txt").write_text(log, encoding="utf-8")
    try:
        pytest_version = version("pytest")
    except PackageNotFoundError:
        pytest_version = None
    record = {
        "schema": 1, "contract": contract, "ci": config,
        "runtime": {"python": sys.version.split()[0], "pytest": pytest_version},
        "run": {"repository": os.getenv("GITHUB_REPOSITORY"), "sha": os.getenv("GITHUB_SHA"),
                "id": os.getenv("GITHUB_RUN_ID"), "attempt": os.getenv("GITHUB_RUN_ATTEMPT")},
        "service": {"advertised_host": live_host, "port": port, "advertised_probe": expected_probe,
                    "configured_probe": configured_probe, "test_responses": test_responses,
                    "test_http_statuses": test_statuses},
        "execution": {"exit_code": exit_code, "tests": read_tests(report),
                      "seconds": round(time.monotonic() - started, 3)},
        "source": (project / "policy.py").read_text(encoding="utf-8"),
        "test_source": (project / "test_policy.py").read_text(encoding="utf-8"),
        "protected_before": before, "protected_after": protected_hashes(project),
    }
    return record
