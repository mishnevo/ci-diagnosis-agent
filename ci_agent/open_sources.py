"""Read bounded, addressable observations from immutable Git objects and run evidence."""
import hashlib
import io
import os
import re
import subprocess
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .actions_transfer import ActionsAPI, timestamp
from .investigation import Unavailable

MAX_BLOB = 8 * 1024 * 1024
MAX_TEXT = 1024 * 1024


_CREDENTIAL = re.compile(
    r"(?i)(?:\b(?:github_pat_[a-z0-9_]{20,}|gh[pours]_[a-z0-9]{20,}|sk-[a-z0-9_-]{18,})\b"
    r"|(?<=://)[^/\s:@]+:[^/\s@]+(?=@))")
_ASSIGNMENT = re.compile(
    r"""(?ix)(\b(?:[a-z0-9_]*_)?(?:token|secret|password|api[_-]?key|access[_-]?key|client[_-]?secret)"""
    r"""["']?[ \t]*[:=][ \t]*)(?:\[redacted\]|"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;}\]]+)""")
_SIGNED_URL = re.compile(r"(?i)([?&](?:sig|signature|x-amz-signature|x-amz-security-token|access_token)=)[^&\s]+")


def clean(text):
    for key in ("CI_AGENT_API_KEY", "GH_TOKEN", "GITHUB_TOKEN"):
        value = os.getenv(key)
        if value:
            text = text.replace(value, "[redacted]")
    text = re.sub(r"(?i)(authorization:\s*(?:bearer|basic)\s+)\S+", r"\1[redacted]", text)
    text = _CREDENTIAL.sub("[redacted]", text)
    text = _ASSIGNMENT.sub(r"\1[redacted]", text)
    return _SIGNED_URL.sub(r"\1[redacted]", text)


def relative(name):
    if (not isinstance(name, str) or not name or len(name) > 512 or name.startswith("/")
            or any(x in {"", ".", "..", ".git"} for x in name.split("/"))
            or "\\" in name or any(ord(c) < 32 for c in name)):
        raise ValueError("Expected a relative repository path")
    return name


def excerpt(data, start=1, find=""):
    if type(start) is not int or start < 1 or not isinstance(find, str) or len(find) > 160:
        raise ValueError("start must be a positive line number; find is a literal substring")
    if isinstance(data, bytes):
        if b"\x00" in data:
            raise ValueError("Binary source; request its archive inventory instead")
        data = data.decode("utf-8-sig", errors="replace")
    lines = clean(data).splitlines()
    pos = start - 1
    if find:
        hit = next((i for i in range(pos, len(lines)) if find.casefold() in lines[i].casefold()), None)
        if hit is None:
            raise ValueError("No matching text in this source from the requested line")
        pos = max(pos, hit - 2)
    if pos >= len(lines):
        raise ValueError("No lines at this position")
    rows = [f"{i + 1}: {lines[i][:480]}" for i in range(pos, min(len(lines), pos + 24))]
    return "\n".join(rows)[:3500]


class Revision:
    def __init__(self, path, ref="HEAD", base=None):
        self.root = Path(path).resolve()
        if self.git("rev-parse", "--show-prefix").strip():
            raise ValueError("--project must be the Git repository root")
        self.sha = self.resolve(ref)
        if base is None:
            parents = self.git("rev-list", "--parents", "-1", self.sha).decode().split()
            self.base = parents[1] if len(parents) > 1 else None
        else:
            self.base = self.resolve(base)
        if self.base is not None and subprocess.run(
                ["git", "-C", str(self.root), "merge-base", "--is-ancestor", self.base, self.sha],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10).returncode:
            raise ValueError("The comparison revision must be an ancestor of the incident")
        self.entries = {}
        self.special = []
        listing = self.git("ls-tree", "-rz", "-r", "-l", self.sha)
        for row in listing.split(b"\0"):
            if not row:
                continue
            fields, path = row.split(b"\t", 1)
            path = relative(path.decode())
            mode, _, oid, size = fields.split()
            if mode not in {b"100644", b"100755"}:
                self.special.append(path)
                continue
            self.entries[path] = (oid.decode(), int(size), mode == b"100755")

    def git(self, *args):
        result = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, timeout=20)
        if result.returncode:
            raise ValueError("Git could not read the requested revision or object")
        return result.stdout

    def resolve(self, ref):
        return self.git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()

    def file(self, path):
        path = relative(path)
        entry = self.entries.get(path)
        if not entry or entry[1] > MAX_TEXT:
            raise ValueError("File unavailable or exceeds the text limit")
        return self.git("cat-file", "blob", entry[0])

    def changes(self, path=""):
        if not self.base:
            raise ValueError("No comparison revision available")
        args = ["--literal-pathspecs", "diff", "--no-ext-diff", "--no-textconv", "--no-renames"]
        if not path:
            return self.git(*args, "--name-status", self.base, self.sha, "--")
        path = relative(path)
        for revision in (self.base, self.sha):
            meta = self.git("ls-tree", "-l", revision, "--", ":(literal)" + path).split(b"\t", 1)[0].split()
            if meta and (meta[1] != b"blob" or int(meta[-1]) > MAX_TEXT):
                raise ValueError("Diff is unavailable or exceeds the text limit")
        return self.git(*args, self.base, self.sha, "--", path)

    def snapshot(self, dest):
        if (self.special or len(self.entries) > 12000 or sum(n for _, n, _ in self.entries.values()) > 160 * MAX_TEXT
                or any(n > MAX_BLOB for _, n, _ in self.entries.values())):
            raise ValueError("Verification requires a bounded regular-file checkout without symlinks or submodules")
        # One Git process for the entire revision. No working-tree files, filters or hooks.
        oids = "".join(oid + "\n" for oid, _, _ in self.entries.values()).encode()
        batch = io.BytesIO(subprocess.run(["git", "-C", str(self.root), "cat-file", "--batch"],
                                          input=oids, capture_output=True, check=True, timeout=30).stdout)
        for path, (oid, size, executable) in self.entries.items():
            if batch.readline().rstrip() != f"{oid} blob {size}".encode():
                raise ValueError("Unexpected blob in the snapshot")
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(batch.read(size))
            if batch.read(1) != b"\n":
                raise ValueError("Incomplete Git object")
            target.chmod(0o755 if executable else 0o644)


class Evidence:
    def __init__(self, logs=(), artifacts=(), *, inventories=()):
        self.logs = self.named(logs)
        self.archives = self.named(artifacts)
        self.inventories = self.named(inventories)
        if self.archives.keys() & self.inventories.keys():
            raise ValueError("Ambiguous artifact name")
        self.context = {"logs": list(self.logs)}

    @staticmethod
    def named(paths):
        values = {}
        for p in paths:
            p = Path(p)
            if not p.is_file() or p.name in values:
                raise ValueError("Evidence files must exist and have distinct names")
            values[p.name] = p
        return values

    @staticmethod
    def read(path):
        with path.open("rb") as fp:
            data = fp.read(MAX_BLOB + 1)
        if len(data) > MAX_BLOB:
            raise ValueError("Source exceeds the read limit")
        return data

    def log(self, name):
        if name not in self.logs:
            raise ValueError("Unknown log name")
        return self.read(self.logs[name])

    def names(self):
        return sorted([*self.archives, *self.inventories])

    def archive(self, name):
        if name not in self.archives:
            raise ValueError("Unknown artifact name")
        return self.read(self.archives[name])


class RunEvidence:
    def __init__(self, api: ActionsAPI, repo, run, attempt, sha):
        if run < 1:
            raise ValueError("Expected a positive run ID")
        latest = api.metadata(f"runs/{run}")
        last = latest.get("run_attempt")
        if type(last) is not int or latest.get("id") != run:
            raise Unavailable("Invalid run metadata")
        attempt = last if attempt is None else attempt
        if not 1 <= attempt <= last:
            raise ValueError("Unknown workflow attempt")
        current = latest if attempt == last else api.metadata(f"runs/{run}/attempts/{attempt}")
        if (current.get("id") != run or current.get("run_attempt") != attempt or current.get("head_sha") != sha
                or (current.get("repository") or {}).get("full_name", "").lower() != repo.lower()):
            raise Unavailable("Run/attempt does not match the checked-out revision and repository")
        self.api, self.run, self.sha = api, run, sha
        self.workflow = current.get("path")
        self.since = timestamp(current.get("run_started_at"))
        self.until = timestamp(api.metadata(f"runs/{run}/attempts/{attempt+1}").get("run_started_at")) if attempt < last else None
        jobs = api.listing(f"runs/{run}/attempts/{attempt}/jobs", "jobs")
        self.jobs = {str(j["id"]): j for j in jobs if j.get("run_id") == run and j.get("head_sha") == sha
                     and j.get("run_attempt", attempt) == attempt}
        self.context = {"repository": repo, "run": run, "attempt": attempt, "logs": [
            {"name": k, "job": clean(str(j.get("name"))), "conclusion": j.get("conclusion"),
             "failed_steps": [clean(str(s.get("name"))) for s in j.get("steps", []) if s.get("conclusion") == "failure"]}
            for k, j in self.jobs.items()]}
        self.catalog = None
        self.cache = {}

    def log(self, name):
        if name not in self.jobs:
            raise ValueError("Unknown job ID for this attempt")
        if name not in self.cache:
            self.cache[name] = self.api.get(f"jobs/{name}/logs")
        return self.cache[name]

    def names(self):
        if self.catalog is None:
            catalog = {}
            for a in self.api.listing(f"runs/{self.run}/artifacts", "artifacts"):
                origin = a.get("workflow_run") or {}
                when = timestamp(a.get("created_at"))
                if (a.get("expired") or when < self.since or self.until and when >= self.until
                        or origin and (origin.get("id") != self.run or origin.get("head_sha") != self.sha
                                       or origin.get("run_attempt", self.context["attempt"]) != self.context["attempt"])):
                    continue
                catalog[str(a["id"])] = a
            self.catalog = catalog
        return [f"{k} {v['name']}" for k, v in self.catalog.items()]

    def archive(self, name):
        self.names()
        if name not in self.catalog:
            raise ValueError("Unknown artifact ID for this attempt")
        data = self.api.get(f"artifacts/{name}/zip")
        digest = self.catalog[name].get("digest")
        if digest and digest != "sha256:" + hashlib.sha256(data).hexdigest():
            raise Unavailable("Artifact digest mismatch")
        return data


def archive_text(data, member):
    try:
        with ZipFile(io.BytesIO(data)) as z:
            entries = z.infolist()
            if len(entries) > 10000:
                raise ValueError("Archive has too many entries")
            if not member:
                return "\n".join(f"{e.filename} ({e.file_size} bytes)" for e in entries)
            matches = [e for e in entries if e.filename == relative(member) and not e.is_dir()]
            if len(matches) != 1 or matches[0].file_size > MAX_TEXT:
                raise ValueError("Missing, ambiguous or oversized archive member")
            with z.open(matches[0]) as source:
                return source.read(MAX_TEXT + 1)
    except (BadZipFile, RuntimeError, NotImplementedError) as e:
        raise ValueError("Unreadable artifact ZIP") from e


def observe(revision, evidence, tool, args):
    schemas = {"files": {"prefix"}, "file": {"path"}, "changes": {"path"}, "log": {"name"},
               "artifacts": set(), "artifact": {"name", "member"}}
    if tool not in schemas or not isinstance(args, dict) or set(args) - schemas[tool] - {"start", "find"}:
        raise ValueError("Unknown tool or arguments")
    if any(not isinstance(v, str) or len(v) > 512 for k, v in args.items() if k != "start"):
        raise ValueError("Tool selectors must be short strings")
    if tool == "files":
        data = "\n".join(p for p in revision.entries if p.startswith(args.get("prefix", "")))
    elif tool == "file":
        data = revision.file(args.get("path", ""))
    elif tool == "changes":
        data = revision.changes(args.get("path", ""))
    elif tool == "log":
        data = evidence.log(args.get("name", ""))
    elif tool == "artifacts":
        data = "\n".join(evidence.names())
    elif args.get("name") in getattr(evidence, "inventories", {}):
        if args.get("member"):
            raise ValueError("The frozen archive is represented only by its inventory")
        data = evidence.read(evidence.inventories[args["name"]])
    else:
        data = archive_text(evidence.archive(args.get("name", "")), args.get("member", ""))
    return excerpt(data, args.get("start", 1), args.get("find", ""))
