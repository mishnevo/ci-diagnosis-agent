"""Private T14 series. Default: exercise all strategies with a scripted transport.

The development workflow is not a holdout runner. Never publish this runner's
inputs, raw responses, blind review files or per-attempt reports.
"""
import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from time import monotonic

from ci_agent.adviser import InvalidCompletion
from . import holdout_modes as modes, holdout_sandbox as box, short_pilot, smoke
from .admission import admit_snapshots
from .admission_sources import metadata, read, require
from .cohort import _hash, _unique
from .holdout_score import score
from .holdout_scripted import ScriptedTransport

LIMITS = dict(short_pilot.LIMITS, max_api_calls=0, max_reruns=0)
REPEATS = 3
FILES = ("smoke_plan.json", "first/smoke.json", "second/smoke.json", "t14/design.json")


def protocol(kit):
    """Pin new code separately; never rewrite the T13.2 lock or reuse its code digest."""
    raw = {name: read(kit / name) for name in FILES}
    require(raw[FILES[1]] == raw[FILES[2]], "The two source receipts disagree")
    spec = dict(version=1, files={name: smoke._sha(data) for name, data in raw.items()},
                code_sha256=smoke.code_digest(), runtime={p: smoke._sha(read(box._ROOT / p)) for p in box._MODULES},
                model=short_pilot.MODEL, tariffs=short_pilot.RATES, parameters={"thinking": "disabled",
                "temperature": "provider_default", "format": "json_object", "max_output": modes.MAX_OUTPUT},
                limits=LIMITS, prompts_sha256=_hash(modes.PROMPTS), modes=list(modes.MODES), repeats=REPEATS)
    return spec, [json.loads(raw[name].decode(), object_pairs_hook=_unique) for name in FILES]


def schedule(plan, receipt, design, spec):
    pin = spec["files"]["smoke_plan.json"]
    require(type(plan["version"]) is int and plan["version"] == 1
            and receipt["ok"] is True and receipt["agent_evaluated"] is False
            and plan["admission_sha256"] == receipt["admission_sha256"]
            and re.fullmatch("[a-f0-9]{64}", plan["admission_sha256"])
            and plan["code_sha256"] == receipt["code_sha256"]
            and pin == receipt["plan_sha256"] == design["plan_sha256"], "Inconsistent source locks")
    ids = {case["code"] for case in plan["cases"].values()}
    require(len(ids) == len(plan["cases"]) == receipt["matched"] == len(receipt["results"]) == 30
            and all(re.fullmatch("[a-f0-9]{32}", code) for code in ids)
            and {r["code"] for r in receipt["results"] if r["matched"] is True} == ids, "Incomplete access receipts")
    # Import the order, never approval or provider settings from the design draft.
    require(design["modes"] == list(modes.MODES) and design["repeats"] == REPEATS, "Wrong comparison")
    result, pairs = [], set()
    for block in design["blocks"]:
        code, repeat, order = block["case"], block["repeat"], block["order"]
        require(code in ids and type(repeat) is int and 1 <= repeat <= REPEATS
                and (code, repeat) not in pairs and type(order) is list
                and sorted(order) == sorted(modes.MODES), "Invalid block")
        pairs.add((code, repeat))
        result.extend(dict(code=code, repeat=repeat, mode=mode) for mode in order)
    require(len(pairs) == len(ids) * REPEATS and len(result) == design["attempts_planned"], "Incomplete design")
    return result


def _prepare(data, plan, receipt):
    report, _, trials = admit_snapshots(data, plan["admission_sha256"])
    require(report["ready"] and trials.keys() == plan["cases"].keys(), "Admission failed")
    first = {r["id"]: r["checks"][0] for r in report["results"]}
    verified = {r["code"]: r["access"] for r in receipt["results"]}
    prepared = {}
    for key, trial in trials.items():
        spec = plan["cases"][key]
        access = smoke._probe(trial, spec, first[key])
        require(access == verified[spec["code"]], "Public input changed")
        packet = smoke._packet(trial, spec)
        request = json.loads(packet["request.json"])
        sources = {p: packet["src/" + p] for p in spec["files"]}
        start = modes.start_packet(request, sources)
        # No guesses about other cases' identifiers in source code. The exact
        # packet, pipeline and first message are checked on both sides.
        prepared[spec["code"]] = (trial, spec, packet, _hash(start), access["contents_sha256"])
    return prepared, report["environment"]


class Boundary:
    """One attempt. Validate each prompt independently of the unprivileged worker."""
    def __init__(self, transport, start_hash, mode):
        self.transport, self.start_hash, self.mode = transport, start_hash, mode
        self.model = transport.model
        self.api_key = getattr(transport, "api_key", None)
        self.calls = []

    def preflight(self, bound, maximum):
        check = getattr(self.transport, "preflight", None)
        return check is None or check(bound, maximum)

    def complete(self, messages, maximum, timeout):
        data = json.loads(messages[1]["content"], object_pairs_hook=_unique)
        phase = data["phase"]
        allowed = {"oneshot"} if self.mode == "B" else {"investigate"} if self.mode == "C" else {"plan", "investigate"}
        prompt = phase
        fields = {"start", "history", "phase", "remaining_reads"}
        if phase == "plan" and self.mode != "D-no-memory":
            fields.update(("known", "rejected"))
        elif phase == "investigate" and self.mode.startswith("D"):
            require(isinstance(data.get("matched_evidence"), dict), "Missing probe references")
            fields.add("matched_evidence")
            prompt = "review"
        require(phase in allowed and data.keys() <= fields
                and messages[0]["content"] == modes.PROMPTS[prompt]
                and _hash(data["start"]) == self.start_hash, "Unexpected model request")
        item = {"request_sha256": _hash(messages), "phase": phase}
        self.calls.append(item)
        try:
            reply, used = self.transport.complete(messages, maximum, timeout)
            item["reply_sha256"] = _hash(reply)
            return reply, used
        except InvalidCompletion as exc:
            # Invalid JSON is a measured method failure, not a network outage.
            # An empty object fails *every* action/plan schema; never pretend
            # that this internal sentinel was the provider's actual answer.
            if (not isinstance(self.transport, short_pilot.PilotTransport)
                    or self.transport.stopped or type(exc.total_tokens) is not int
                    or exc.total_tokens <= 0):
                raise
            item["invalid_completion"] = True
            return {}, exc.total_tokens
        finally:
            if isinstance(self.transport, short_pilot.PilotTransport):
                response = self.transport._request
                item.update(response.metadata, usage=response.usage)


def _attempt(item, prepared, transport):
    trial, _, packet, start_hash, digest = prepared
    bridge = Boundary(transport, start_hash, item["mode"])
    markers = [trial.case[k] for k in ("diagnosis", "action", "scope", "family")]
    markers.extend(trial.case[k]["sha"] for k in ("bad", "fix") if k in trial.case)
    try:
        result = box.execute(packet, item["mode"], bridge, LIMITS, markers)
    except box.BudgetStop:
        result = {"status": "budget_exhausted"}
    except box.ProviderError:
        result = {"status": "provider_error"}
    except (OSError, ValueError, subprocess.SubprocessError):
        result = {"status": "environment_error"}
    return {**item, "input_sha256": digest, "start_sha256": start_hash, "calls": bridge.calls,
            "result": result}


def _script_ok(record):
    mode, result = record["mode"], record["result"]
    calls = record["calls"]
    phases = ["oneshot"] if mode == "B" else ["investigate" if mode == "C" else "plan", "investigate"]
    return (result["status"] == "abstained" and [c["phase"] for c in calls] == phases
            and result["usage"]["probes"] == len(phases) - 1
            and len(result["observations"]) == len(phases) - 1
            and all("reply_sha256" in c and "usage" not in c for c in calls))


def _assess(record, prepared, review):
    trial, spec, _, _, _ = prepared
    result = record["result"]
    if result["status"] not in ("proposed", "abstained"):
        return {"status": result["status"], "file": "missing"}
    proposal = result["proposal"]
    verdict = score(trial, proposal, visible=spec["files"])
    paths = (trial.case["path"], *trial.case.get("alternatives", []))
    verdict["file"] = ("missing" if "location" not in proposal
                       else "match" if proposal["location"] in paths else "mismatch")
    if verdict["status"] == "review":
        # Deliberately omit the strategy, hypothesis trace and attempt order.
        review[verdict["decision_sha256"]] = {"code": spec["code"], "proposal": proposal}
    return verdict


def _write(path, obj):
    with path.open("xb") as stream:
        stream.write(smoke._bytes(obj) + b"\n")


def _script_record(record):
    # Exclude only the wall clock, not the trace, token reservations or evidence.
    result = record["result"].copy()
    usage = result.get("usage", {}).copy()
    usage.pop("elapsed_seconds", None)
    result["usage"] = usage
    return {**record, "result": result}


def _gate(out, lock, rows, prepared, environment):
    manifest = metadata(out / "manifest.json")
    require(manifest["provider"] == "scripted" and manifest["max_usd"] == "0"
            and manifest["lock_sha256"] == _hash(manifest["protocol"]) == lock
            and manifest["order"] == rows and manifest["environment"] == environment, "Changed offline manifest")
    frozen = metadata(out / "frozen.json")
    require(frozen["lock_sha256"] == lock and len(frozen["attempts_sha256"]) == len(rows),
            "Incomplete frozen set")
    report = metadata(out / "summary.json")
    require(report["provider"] == "scripted" and report["ok"] is True
            and report["lock_sha256"] == lock and report["provider_calls"] == 0
            and report["attempts"] == len(rows) and report["statuses"] == {"abstained": len(rows)}
            and report["stop_reason"] is None
            and report["scripted_calls"] == sum(1 if r["mode"] == "B" else 2 for r in rows),
            "Incomplete offline gate")
    digests = []
    for i, item in enumerate(rows):
        record = metadata(out / "attempts" / f"{i:04d}.json")
        require(_hash(record) == frozen["attempts_sha256"][i]
                and all(record[k] == v for k, v in item.items()) and _script_ok(record)
                and record["start_sha256"] == prepared[item["code"]][3]
                and record["input_sha256"] == prepared[item["code"]][4], "Mismatched offline attempt")
        digests.append(_hash(_script_record(record)))
    require(_hash(digests) == report["series_sha256"], "Gate digest mismatch")


def _pair_plans(pairs):
    """Conservative H2 audit: never silently replace a divergent/missing pair."""
    audit = []
    for (code, repeat), plans in pairs.items():
        left, right = plans.get("D"), plans.get("D-fixed")
        status = "missing" if not (left and right) else "identical" if left == right else "different"
        audit.append(dict(code=code, repeat=repeat, status=status, plan_hashes=plans))
    return audit


def collect(out, rows, prepared, live, lock):
    """No result reaches a worker. Freeze the entire series before action scoring."""
    attempts = out / "attempts"
    attempts.mkdir(mode=0o700)
    hashes, digests, statuses, calls = [], [], Counter(), []
    stopped, ok = None, True
    for i, item in enumerate(rows):
        inputs = prepared[item["code"]]
        if stopped:
            record = {**item, "input_sha256": inputs[4], "start_sha256": inputs[3],
                      "result": {"status": "not_started"}, "calls": []}
        else:
            record = _attempt(item, inputs, live if live else ScriptedTransport())
            if live:
                stopped = live.stopped
                if record["result"]["status"] in ("environment_error", "provider_error") and not stopped:
                    stopped = "Interrupted after an environment or provider failure"
            else:
                ok = _script_ok(record) and ok
        calls.extend(record["calls"])
        statuses[record["result"]["status"]] += 1
        _write(attempts / f"{i:04d}.json", record)
        hashes.append(_hash(record))
        digests.append(_hash(record if live else _script_record(record)))
    _write(out / "frozen.json", {"lock_sha256": lock, "attempts_sha256": hashes})
    report = dict(lock_sha256=lock, attempts=len(rows), statuses=dict(statuses), series_sha256=_hash(digests),
                  provider=live.model if live else "scripted", provider_calls=len(calls) if live else 0,
                  scripted_calls=0 if live else len(calls), ok=ok and not stopped, stop_reason=stopped)
    if live:
        low, high = short_pilot.estimate(calls) if calls else (0, 0)
        report.update(max_usd=live.max_usd, estimated_low_usd=low, estimated_high_usd=high,
                      tokens=sum(c["usage"]["total_tokens"] for c in calls) if high is not None else None)
        verdicts, reviews, pairs = [], {}, {}
        for i, item in enumerate(rows):
            record = metadata(attempts / f"{i:04d}.json")
            require(_hash(record) == hashes[i], "Changed attempt")
            if item["mode"] in ("D", "D-fixed"):
                plans = record["result"].get("plans")
                pair = pairs.setdefault((item["code"], item["repeat"]), {})
                pair[item["mode"]] = _hash(plans) if plans else None
            started = monotonic()
            verdict = _assess(record, prepared[item["code"]], reviews)
            verdicts.append({**item, **verdict, "evaluation_seconds": monotonic() - started})
        _write(out / "verdicts.json", verdicts)
        _write(out / "review.json", reviews)
        _write(out / "h2.json", _pair_plans(pairs))
        report["outcomes"] = dict(Counter(v["status"] for v in verdicts))
        if report["outcomes"].get("environment_error"):
            report["ok"] = False
    _write(out / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path)
    parser.add_argument("--fingerprint", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expect-lock")
    parser.add_argument("--provider", choices=("scripted", short_pilot.MODEL), default="scripted")
    parser.add_argument("--max-usd", type=short_pilot.usd_limit)
    parser.add_argument("--gate", type=Path)
    args = parser.parse_args(argv)
    try:
        live = args.provider != "scripted"
        secret = os.environ.pop("CI_AGENT_API_KEY", "").strip()
        os.environ.pop("DEEPSEEK_API_KEY", None)
        spec, (plan, receipt, _, design) = protocol(args.kit)
        lock = _hash(spec)
        rows = schedule(plan, receipt, design, spec)
        if args.fingerprint:
            print(lock)
            return 0
        require(lock == args.expect_lock and args.data and args.out and not args.out.exists(), "Check lock and paths")
        require((live and args.max_usd and args.gate and secret)
                or (not live and not args.gate and not args.max_usd), "Check provider, gate, key and budget")
        prepared, environment = _prepare(args.data, plan, receipt)
        if live:
            _gate(args.gate, lock, rows, prepared, environment)
        args.out.mkdir(mode=0o700, parents=True)
        _write(args.out / "manifest.json", {"protocol": spec, "lock_sha256": lock, "environment": environment,
               "order": rows, "provider": args.provider, "max_usd": args.max_usd or "0"})
        transport = short_pilot.PilotTransport(secret, args.max_usd) if live else None
        report = collect(args.out, rows, prepared, transport, lock)
    except smoke.ERRORS + (SyntaxError, AttributeError, IndexError) as exc:
        parser.error(f"Check private files, provider, hashes, environment and fresh output ({type(exc).__name__})")
    print(f'{len(rows)} attempts; {report["provider_calls"]} remote calls; ok={report["ok"]}')
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
