"""Small, explicit, single-pass model pilot. Published rates are estimates, not a bill."""

import os
import random
from datetime import datetime, timezone

from ci_agent.adviser import ChatCompletions
from .compare_cost import accounting

MODEL = "deepseek-flash"
URL = "https://api.deepseek.com"
SEED = 20261212
LIMITS = dict(seconds=150, reserve_seconds=3, max_tokens=64000, max_reruns=2, max_retries=0,
              max_model_calls=8, max_api_calls=30, max_probes=14)

# Published USD per million tokens. The service alias can move to another version.
# Keep both rates instead of assuming a particular time zone or holiday calendar.
RATES = {
    "source": "https://api-docs.deepseek.com/quick_start/pricing/",
    "as_of": "2026-12-12", "documented_version": "DeepSeek-V4.1-Flash-1017",
    "off_peak": dict(version="2026-12-12/off-peak", model=MODEL, cached_input_per_million=0.003,
                     input_per_million=0.15, output_per_million=0.6),
    "peak": dict(version="2026-12-12/peak", model=MODEL, cached_input_per_million=0.006,
                 input_per_million=0.30, output_per_million=1.20),
}


def schedule(cases, modes, repeats, seed):
    """Randomize within each complete repeat without changing the incident weights."""
    rng = random.Random(seed)
    result = []
    for number in range(1, repeats + 1):
        block = [{"case": key, "mode": mode, "repeat": number} for key in cases for mode in modes]
        if seed is not None:
            rng.shuffle(block)
        result.extend(block)
    return result


def transport():
    # Do not pass the provider key to Git or verification subprocesses.
    secret = os.environ.pop("CI_AGENT_API_KEY", "").strip()
    if not secret:
        return None
    return ChatCompletions(URL, MODEL, secret)


def estimate(events):
    """Report a range only when all model calls have consistent billable counts."""
    if any(e.get("response_model", MODEL) not in (MODEL, RATES["documented_version"]) for e in events):
        return None, None
    return tuple(accounting(events, MODEL, RATES[k])["cost_usd"] for k in ("off_peak", "peak"))


def receipt(rows, provider):
    attempted = [r for r in rows if r["model_calls"]]
    priced = [r for r in attempted if r["estimated_low_usd"] is not None and r["estimated_high_usd"] is not None]
    # A lost run can include requests for which no provider envelope was received.
    incomplete = any(r["status"] == "execution_error" and r["mode"] != "A" for r in rows)

    def total(key):
        if incomplete or not attempted or any(r[key] is None for r in attempted):
            return None
        return round(sum(r[key] for r in attempted), 10)

    max_calls = sum(0 if r["mode"] == "A" else 1 if r["mode"] == "B" else LIMITS["max_model_calls"] for r in rows)
    return {"provider": provider, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "attempted_runs": len(attempted), "priced_runs": len(priced), "max_model_calls": max_calls,
            "model_calls": total("model_calls") if incomplete or attempted else 0,
            "reported_tokens": total("reported_tokens"), "estimated_low_usd": total("estimated_low_usd"),
            "estimated_high_usd": total("estimated_high_usd"),
            "tariff_reference": RATES["source"] if provider == "chat-completions" else None}
