"""Small, explicit, single-pass model pilot. Published rates are estimates, not a bill."""

import argparse
import os
import random
import re
from datetime import datetime, timezone
from decimal import Decimal

from ci_agent.adviser import ChatCompletions
from .compare_cost import _price, accounting, validate_tariff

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


def usd_limit(value):
    """Keep the original decimal in the manifest, without passing through a float."""
    if (not isinstance(value, str) or not re.fullmatch(r"(?:[0-9]+(?:[.][0-9]+)?|[.][0-9]+)", value)
            or Decimal(value) <= 0):
        raise argparse.ArgumentTypeError("Expected a positive decimal amount in USD")
    return value


def _measured(event):
    usage = event.get("usage") or {}
    total = usage.get("total_tokens") if isinstance(usage, dict) else None
    return (event.get("response_model") in (MODEL, RATES["documented_version"])
            and type(total) is int and total > 0)


class PilotTransport(ChatCompletions):
    """One sequential USD allowance across all cases, modes and repair turns."""

    def __init__(self, secret, max_usd):
        super().__init__(URL, MODEL, secret)
        self.max_usd = usd_limit(max_usd)
        self.spent = Decimal(0)
        self.stopped = None
        self._reserved = None
        self.tariff = validate_tariff(RATES.get("peak"))
        low = validate_tariff(RATES.get("off_peak"))
        for tariff in (self.tariff, low):
            if (tariff["model"] != MODEL or tariff["input_per_million"] <= 0
                    or tariff["output_per_million"] <= 0
                    or not 0 <= tariff.get("cached_input_per_million", -1) <= tariff["input_per_million"]):
                raise ValueError("Missing or unusable pilot tariff")
        if (any(not isinstance(RATES.get(k), str) or not RATES[k].strip() for k in ("source", "documented_version"))
                or any(low[k] > self.tariff[k] for k in ("input_per_million", "output_per_million",
                                                          "cached_input_per_million"))):
            raise ValueError("Invalid pilot tariff reference or range")

    def preflight(self, prompt_bound, output_limit):
        # The adviser bounds the input in UTF-8 bytes. Never assume a cache hit.
        if self.stopped:
            return False
        reserve = _price({"prompt_tokens": prompt_bound, "prompt_cache_hit_tokens": 0,
                          "completion_tokens": output_limit}, self.tariff)
        if reserve is None or self.spent + reserve > Decimal(self.max_usd):
            self.stopped = "Series stopped before exceeding the estimated USD limit"
            return False
        self._reserved = reserve
        return True

    def complete(self, messages, max_output, timeout):
        if self.stopped or self._reserved is None:
            raise ValueError("Missing USD reservation")
        reserved, self._reserved = self._reserved, None
        try:
            return super().complete(messages, max_output, timeout)
        finally:
            # Even an invalid JSON action may be billed. The transport clears the
            # request metadata before sending, including when a network error follows.
            usage = self._request.usage
            event = {**self._request.metadata, "usage": usage}
            charge = _price(usage, self.tariff) if _measured(event) else None
            if charge is None:
                self.stopped = "Series stopped because the response model or usage could not be priced"
            else:
                self.spent += charge
                if charge > reserved:
                    self.stopped = "Series stopped because the estimated charge exceeded its reservation"


def transport(max_usd):
    # Do not pass the provider key to Git or verification subprocesses.
    secret = os.environ.pop("CI_AGENT_API_KEY", "").strip()
    if not secret:
        return None
    return PilotTransport(secret, max_usd)


def estimate(events):
    """Report a range only when all model calls have consistent billable counts."""
    if any(not _measured(e) for e in events
           if e.get("status") != "budget_exhausted" or "charged_tokens" in e):
        return None, None
    return tuple(accounting(events, MODEL, RATES[k])["cost_usd"] for k in ("off_peak", "peak"))


def receipt(rows, provider, live=None):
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
            "max_usd": live.max_usd if live else None, "stop_reason": live.stopped if live else None,
            "attempted_runs": len(attempted), "priced_runs": len(priced), "max_model_calls": max_calls,
            "model_calls": total("model_calls") if incomplete or attempted else 0,
            "reported_tokens": total("reported_tokens"), "estimated_low_usd": total("estimated_low_usd"),
            "estimated_high_usd": total("estimated_high_usd"),
            "tariff_reference": RATES["source"] if provider == "chat-completions" else None}


def receipt_summary(data):
    """Show aggregate pilot costs even when no custom per-row tariff was supplied."""
    calls = data["model_calls"]
    tokens = data["reported_tokens"]
    low, high = data["estimated_low_usd"], data["estimated_high_usd"]
    amount = f"от {low:.9f} до {high:.9f} USD" if None not in (low, high) else "нет полной оценки"
    limit = data.get("max_usd")
    limit_text = f"Лимит серии — {limit} USD." if limit else "Лимит серии не указан."
    lines = ["", "## Расходы на вызовы DeepSeek", "",
             f"Запросы к модели — {calls if calls is not None else 'нет данных'} из {data['max_model_calls']}. "
             f"Токены по данным API — {tokens if tokens is not None else 'нет данных'}.",
             f"Расчёт по сохранённым тарифам — {amount}. {limit_text}"]
    if data.get("stop_reason"):
        lines += ["", data["stop_reason"]]
    return "\n".join(lines)
