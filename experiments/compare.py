"""Run a paired development comparison. Only --provider chat-completions may contact a model."""
import argparse
import hashlib
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from ci_agent.adviser import Adviser, ChatCompletions, COMPARISON_OUTPUT_LIMIT, LOCATION_PROMPT, PROMPTS, RESPONSE_PROMPT
from ci_agent.incident_graph import IncidentGraph
from ci_agent.investigation import Budget
from ci_agent.observations import read_json, write_json
from ci_agent.open_investigation import investigate
from ci_agent.open_sources import Evidence, Revision
from ci_agent.open_verify import Contract, Verifier

from . import check_trace, compare_baselines, compare_cases, short_pilot
from .compare_calibration import apply_costs, calibrate
from .compare_cases import digest, input_digest
from .compare_cost import accounting, validate_tariff
from .compare_replay import ScriptedReplay
from .compare_summary import DIMENSIONS, OUTCOMES, write_summary
from .open_transfer import _git

MODES = ("A", "B", "C", "D", "D-fixed", "D-no-graph", "D-no-memory", "D-no-precheck")
LIMITS = dict(seconds=180, reserve_seconds=3, max_tokens=180000, max_reruns=2, max_retries=0,
              max_model_calls=16, max_api_calls=30, max_probes=14)


class _SharedBaseline(Verifier):
    def run(self, patch, budget, **kwargs):
        if patch is None:
            # check_logs consumes the full output, so each caller needs its own copy.
            return read_json(self.recording)
        return super().run(patch, budget, **kwargs)


def _proposal(report, sha):
    if "proposal" in report:
        return report["proposal"]
    finding = (report.get("clarification") if report["status"] == "needs_clarification" else None)
    finding = finding or report.get("diagnosis") or {}
    proposal = {"sha": sha, "location": finding.get("location"), "cause": finding.get("cause")}
    if "localization" in finding:
        proposal["localization"] = finding["localization"]
    if report["status"] in ("verified_repair", "recommendation"):
        proposal["patch"] = report["attempts"][-1]["patch"]
    elif report["status"] == "proposed":
        proposal["patch"] = report["unverified_proposal"]
    elif report["status"] == "needs_clarification":
        proposal["question"] = report["question"]
    return proposal


def _attempt(folder, work, case, mode, transport, calibration, limits):
    """The strategy sees the public input and one transport, never an evaluator or answer key."""
    if input_digest(folder) != case["inputs_sha256"]:
        raise ValueError("The frozen incident inputs changed")
    _git(work, "clone", "--quiet", "--no-hardlinks", "--", str(folder.resolve() / "project"), "project")
    revision = Revision(work / "project")
    start = read_json(folder / "start.json")
    if (revision.git("status", "--porcelain") or revision.sha != case["sha"]
            or revision.sha != start["sha"] or digest(start) != case["start_sha256"]):
        raise ValueError("Unexpected incident revision or start packet")
    if case.get("external"):
        from .external_cases import evidence
        source = evidence(folder)
    else:
        source = Evidence(sorted((folder / "logs").iterdir()))
    if mode == "A":
        return compare_baselines.rules(revision, source, start, Budget(**limits))
    adviser = Adviser(transport)
    if mode == "B":
        return compare_baselines.oneshot(revision, start, adviser, Budget(**limits))
    graph = IncidentGraph(read_json(folder / "graph.json"), revision, source)
    try:
        apply_costs(graph, calibration)
    except ValueError as exc:
        return {"status": "calibration_unavailable", "reason": str(exc)}
    verifier = _SharedBaseline(revision, Contract(folder / "contract.json"), work / "snapshot", case["image"])
    verifier.recording = folder / "baseline.json"
    policy = {"C": "model", "D-fixed": "fixed"}.get(mode, "adaptive")
    report = investigate(revision, source, adviser, Budget(**limits), verifier, start["symptom"],
                         policy=policy, graph=graph, comparison=start,
                         ablation=mode.removeprefix("D-no-") if mode.startswith("D-no-") else None)
    if mode.startswith("D"):
        report["replayed_probes"] = check_trace.check(report)
    return report


def _version():
    root = Path(__file__).resolve().parents[1]
    files = sorted(p for directory in ("ci_agent", "experiments") for p in (root / directory).glob("*.py"))
    fingerprint = digest({p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    try:
        version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        modified = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "ci_agent", "experiments"],
                                                cwd=root))
    except (OSError, subprocess.SubprocessError):
        version, modified = None, None
    return {"commit": version, "modified": modified, "modules_sha256": fingerprint}


def _settings(args, live, calibration):
    tariff = validate_tariff(read_json(args.tariff)) if args.tariff else None
    model = live.model if live else "replay" if args.provider == "replay" else None
    if tariff and tariff["model"] != model:
        raise ValueError("Tariff model does not match the selected model")
    return {"version": 3, "series": "development", "code": _version(), "provider": args.provider,
            "max_usd": args.max_usd,
            "short_pilot": args.short_pilot, "seed": args.seed,
            "order": short_pilot.schedule(args.cases, args.modes, args.repeats, args.seed),
            "reference_rates": short_pilot.RATES if args.short_pilot and live else None,
            "model": model, "provider_host": urlsplit(live.url).hostname if live else None,
            "parameters": {"format": "json_object", "thinking": "disabled" if live and live.deepseek else "default",
                           "temperature": "provider_default", "max_output_tokens": COMPARISON_OUTPUT_LIMIT},
            "limits": short_pilot.LIMITS if args.short_pilot else LIMITS,
            "prompts_sha256": digest([PROMPTS, RESPONSE_PROMPT, LOCATION_PROMPT]),
            "modes": args.modes, "repeats": args.repeats, "tariff": tariff,
            "calibration_sha256": digest(calibration)}


def _collect(out, case, mode, repeat, settings, live, turns, calibration, position, stopped):
    provider = "rules" if mode == "A" else settings["provider"]
    model = None if mode == "A" else settings["model"]
    folder = out / "inputs" / case["case"]
    path = Path("runs") / case["case"] / mode / f"{repeat:03}.json"
    try:
        if case.get("unavailable"):
            report = {"status": "input_unavailable", "reason": case["unavailable"]}
        elif provider == "chat-completions" and (live is None or stopped):
            report = {"status": "provider_unavailable", "reason": stopped or "Missing or invalid model configuration"}
        else:
            transport = ScriptedReplay(turns[mode[0]]) if provider == "replay" else live
            with tempfile.TemporaryDirectory(prefix="ci-comparison-") as work:
                report = _attempt(folder, Path(work), case, mode, transport, calibration, settings["limits"])
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        # Keep the entire matrix, fail the CLI afterwards. Never print an API response.
        report = {"status": "execution_error", "reason": type(exc).__name__}
    status = report["status"]
    supported = status not in {"unsupported", "input_unavailable", "provider_unavailable", "execution_error",
                               "calibration_unavailable"}
    plans = [plan["hypotheses"] for plan in report.get("plans", [])]
    usage = report.get("usage", {})
    events = report.get("events", [])
    # A refusal by the shared spending limit censors this trial. Per-trial
    # resource exhaustion remains a measurable outcome of the strategy.
    if events and events[-1].get("scope") == "series" and events[-1]["status"] == "budget_exhausted":
        supported = False
        report["reason"] = events[-1]["reason"]
    http_status = next((e["http_status"] for e in events if "http_status" in e), None)
    low, high = short_pilot.estimate(events) if settings["reference_rates"] else (None, None)
    row = {"case": case["case"], "family": case["family"], "mode": mode, "repeat": repeat, "sha": case["sha"],
           "position": position, "http_status": http_status, "estimated_low_usd": low, "estimated_high_usd": high,
           "start_sha256": case["start_sha256"], "settings_sha256": digest(settings),
           "plans_sha256": digest(plans) if plans else None,
           "code_commit": settings["code"]["commit"], "provider": provider, "model": model,
           "supported": supported, "status": status, "reason": report.get("reason") or status,
           **{k: usage.get(k) for k in ("elapsed_seconds", "probes", "model_calls", "api_calls",
                                        "verification_runs", "charged_tokens")},
           **accounting(events, model, settings["tariff"]), "report": path.as_posix()}
    (out / path).parent.mkdir(parents=True, exist_ok=True)
    write_json(out / path, {"run": row, "investigation": report, "proposal": _proposal(report, case["sha"])})
    return row


def _score(task):
    # This process is started only after all strategies have finished.
    from .compare_evaluator import answer_key, evaluate

    out, row, case, *private = task
    path = out / row["report"]
    raw = read_json(path)
    started = perf_counter()
    if not row["supported"]:
        grade = {"status": "not_applicable", "available": False}
    else:
        folder = out / "inputs" / row["case"]
        try:
            if input_digest(folder) != case["inputs_sha256"]:
                raise ValueError("Frozen inputs changed before assessment")
            if case.get("external"):
                expected, = private
                if expected["sha"] != case["sha"]:
                    raise ValueError("Assessment belongs to a different incident revision")
            else:
                expected = answer_key(row["case"], case["sha"])
            grade = evaluate(folder, expected, raw["proposal"], image=case["image"],
                             packet=read_json(folder / "start.json"), investigation=raw["investigation"])
        except (ValueError, OSError) as exc:
            grade = {"status": "evaluation_unavailable", "available": False, "reason": type(exc).__name__}
    row.update(evaluation_status=grade["status"], evaluation_seconds=round(perf_counter() - started, 4))
    row.update({name: grade.get(name) if grade["available"] or name == "localized" else None for name in OUTCOMES})
    for field in DIMENSIONS:
        row["localization_" + field] = grade.get("localization", {}).get(field)
    write_json(path, {**raw, "run": row, "evaluation": grade})
    return row


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, mode=0o700)
    if args.external:
        from . import external_cases
        external = external_cases.descriptors(args.external)
        if not args.assessment.is_file() or args.assessment.is_symlink():
            raise ValueError("Missing or unavailable private assessment file")
        args.cases = list(external)
        if args.short_pilot and len(external) > 3:
            raise ValueError("A short pilot allows up to three external cases")
        (out / ".gitignore").write_text("*\n", encoding="utf-8")
    live = None
    if args.provider == "chat-completions" and set(args.modes) != {"A"}:
        try:
            live = short_pilot.transport(args.max_usd) if args.short_pilot else ChatCompletions.configured()
        except ValueError:
            pass  # Persist explicit provider_unavailable rows even when no model is configured.
    cases, turns, development = {}, {}, []
    # Only slot c has two copies for timing a real byte comparison.
    ids = list(args.cases)
    if not args.calibration and {"01", "02"}.intersection(ids) and "03" not in ids:
        ids.append("03")
    for key in ids:
        folder = out / "inputs" / key
        if args.external:
            try:
                cases[key], turns[key] = external_cases.prepare(folder, external[key],
                                                               replay=args.provider == "replay", image=args.image)
                if args.provider == "replay" and any(not turns[key].get(m[0]) for m in args.modes if m != "A"):
                    raise ValueError("Missing selected mode in external Replay")
            except (OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                raise ValueError(f"{key}: unavailable external input ({type(exc).__name__})") from None
            development.append(folder)
            continue
        try:
            cases[key], turns[key] = compare_cases.prepare(folder, key, replay=args.provider == "replay", image=args.image)
            development.append(folder)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            cases[key] = {"case": key, "family": compare_cases.CASES[key][0], "sha": None,
                          "start_sha256": None, "unavailable": str(exc)[:300]}
            turns[key] = {}
    if args.calibration:
        calibration = read_json(args.calibration)
    elif args.external:
        # A missing transfer observation cannot supply a duration for calibration.
        # Use an explicitly equal cost unless the operator supplied frozen timings.
        kinds = {op["op"] for folder in development
                 for op in read_json(folder / "start.json")["operations"].values()}
        calibration = {"version": 1, "clock": "equal", "seconds": dict.fromkeys(sorted(kinds), 1)}
    else:
        calibration = calibrate(development, args.samples, allow_partial=True) if development else {}
    settings = _settings(args, live, calibration)
    if args.external:
        settings["external"] = True
    write_json(out / "calibration.json", calibration)
    write_json(out / "manifest.json", {"settings": settings, "settings_sha256": digest(settings),
                                       "cases": [cases[k] for k in args.cases]})
    tasks, stopped = [], None
    for position, trial in enumerate(settings["order"], 1):
        key, mode, repeat = trial["case"], trial["mode"], trial["repeat"]
        row = _collect(out, cases[key], mode, repeat, settings, live, turns[key], calibration, position, stopped)
        tasks.append((out, row, cases[key]))
        if args.short_pilot and row["http_status"] in (401, 402, 403, 429):
            stopped = f'Series stopped after HTTP {row["http_status"]}'
            live.stopped = stopped
        elif args.short_pilot and live and live.stopped:
            stopped = live.stopped
        print(key, mode, repeat, row["status"], flush=True)
    if live and args.short_pilot:
        live.api_key = None
    if args.short_pilot:
        # A bad private rubric or failed scoring worker must not lose the cost record.
        write_json(out / "receipt.json", short_pilot.receipt([task[1] for task in tasks], args.provider, live))
    if args.external:
        # Reference data is opened only after the final strategy has stopped.
        from .external_assessment import load_assessments
        private = load_assessments(args.assessment, args.cases)
        write_json(out / "grading.json", {"assessment_sha256": digest(private)})
        tasks = [(*task, private[task[1]["case"]]) for task in tasks]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(_score, tasks))
    summary = write_summary(out, sorted(rows, key=lambda r: (r["repeat"], r["case"], args.modes.index(r["mode"]))))
    print(f'{summary["runs"]} runs on {summary["cases"]} development cases. See {out / "summary.md"}')
    if stopped:
        print(stopped)
        return 1
    return int(any(row["status"] in {"execution_error", "input_unavailable", "provider_unavailable", "provider_error",
                                     "verification_unavailable", "not_reproduced", "calibration_unavailable"}
                   or row["evaluation_status"] in {"evaluation_unavailable", "not_reproduced"} for row in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the series")
    parser.add_argument("--image", help="local verification image, otherwise Bubblewrap")
    parser.add_argument("--cases", nargs="+", choices=compare_cases.CASES)
    parser.add_argument("--external", type=Path, nargs="+", help="trusted development incident descriptors")
    parser.add_argument("--assessment", type=Path, help="private external reference file, opened after collection")
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--seed", type=int, help="shuffle attempts within each repeat using this seed")
    parser.add_argument("--short-pilot", action="store_true", help="one pass, A-D, up to three cases. "
                        "With --provider chat-completions use the fixed DeepSeek endpoint and lower limits")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--provider", choices=("replay", "chat-completions"), default="replay")
    parser.add_argument("--max-usd", type=short_pilot.usd_limit,
                        help="required estimated spending limit across all calls in a paid short pilot")
    parser.add_argument("--tariff", type=Path, help="frozen USD tariff JSON for this model")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--calibration", type=Path, help="reuse a frozen calibration JSON")
    args = parser.parse_args(argv)
    if bool(args.external) != bool(args.assessment) or (args.external and args.cases):
        parser.error("Use --external together with --assessment and without --cases")
    if args.external and args.provider == "chat-completions" and not args.short_pilot:
        parser.error("A live external development pilot requires --short-pilot and --max-usd")
    if args.short_pilot:
        args.cases = args.cases or ["03"]
        args.modes = args.modes or list("ABCD")
        if len(args.cases) > 3 or args.repeats != 1 or not set(args.modes) <= set("ABCD"):
            parser.error("A short pilot accepts one repeat of A-D on at most three cases")
        if args.seed is None:
            args.seed = short_pilot.SEED
    else:
        args.cases = args.cases or list(compare_cases.CASES)
        args.modes = args.modes or list(MODES)
    paid_pilot = args.short_pilot and args.provider == "chat-completions" and set(args.modes) != {"A"}
    if paid_pilot and args.max_usd is None:
        parser.error("Set --max-usd for a paid short pilot")
    if args.max_usd is not None and not paid_pilot:
        parser.error("--max-usd applies only to a short pilot with a live model")
    if min(args.repeats, args.samples) < 1:
        parser.error("Use positive repeat and sample counts")
    if any(len(set(keys)) != len(keys) for keys in (args.cases, args.modes)):
        parser.error("Do not duplicate cases or modes. Use --repeats for additional trials")
    try:
        return run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
