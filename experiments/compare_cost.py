"""Report measured token counts separately from the investigator's token reservations."""
import math
from decimal import Decimal


def validate_tariff(tariff):
    """Rates are in USD per million tokens, for one explicitly identified model."""
    required = {"version", "model", "input_per_million", "output_per_million"}
    if (not isinstance(tariff, dict) or not required <= tariff.keys()
            or set(tariff) - required - {"cached_input_per_million"}):
        raise ValueError("Expected a versioned tariff for a single model")
    version = tariff["version"]
    if not ((type(version) is int and version > 0) or (isinstance(version, str) and version.strip())):
        raise ValueError("A tariff needs a version")
    if not isinstance(tariff["model"], str) or not tariff["model"].strip():
        raise ValueError("A tariff needs a model")
    for key in set(tariff) - {"version", "model"}:
        rate = tariff[key]
        if type(rate) not in (int, float) or not 0 <= rate < float("inf"):
            raise ValueError("Expected finite nonnegative USD rates")
    return tariff


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _total(values):
    return sum(values) if values and None not in values else None


def _price(usage, tariff):
    """Charge cached tokens only once, and only when a cache split can be priced."""
    prompt, output = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if _count(prompt) is None or _count(output) is None:
        return None
    if "total_tokens" in usage and prompt + output != usage["total_tokens"]:
        return None
    hit = _count(usage.get("prompt_cache_hit_tokens"))
    miss = _count(usage.get("prompt_cache_miss_tokens"))
    if hit is None and miss is not None:
        hit = prompt - miss
    if hit is not None and (not 0 <= hit <= prompt or miss is not None and hit + miss != prompt):
        return None
    regular = Decimal(str(tariff["input_per_million"]))
    cached = Decimal(str(tariff.get("cached_input_per_million", regular)))
    if cached != regular and hit is None:
        return None
    # Without a separate cache rate the contract declares a flat input price.
    return (prompt * regular + (hit or 0) * (cached - regular)
            + output * Decimal(str(tariff["output_per_million"]))) / 1_000_000


def accounting(events, model, tariff=None):
    """No synthetic usage for Replay, missing responses or checks stopped before a request."""
    if tariff is not None:
        validate_tariff(tariff)
    prompts, completions, totals, prices = [], [], [], []
    for event in events:
        if event.get("status") == "budget_exhausted" and "charged_tokens" not in event:
            continue
        usage = event.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt = _count(usage.get("prompt_tokens"))
        output = _count(usage.get("completion_tokens"))
        total = _count(usage.get("total_tokens", event.get("reported_tokens")))
        if total is None and prompt is not None and output is not None:
            total = prompt + output
        prompts.append(prompt)
        completions.append(output)
        totals.append(total)
        price = None
        # A billed completion can still be malformed or exceed the investigation budget.
        if (tariff and tariff["model"] == model
                and total is not None and event.get("reported_tokens", total) in (None, total)):
            price = _price({**usage, "total_tokens": total}, tariff)
        prices.append(price)
    cost = _total(prices)
    return {"prompt_tokens": _total(prompts), "completion_tokens": _total(completions),
            "reported_tokens": _total(totals),
            "cost_usd": float(cost) if cost is not None and math.isfinite(float(cost)) else None}
