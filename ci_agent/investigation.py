"""Evidence-driven diagnosis (algorithm 2.1). Profiles define observations, not their order."""

import math
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Callable


class Unavailable(Exception):
    """A source cannot supply complete evidence for this attempt."""


@dataclass(frozen=True)
class Probe:
    key: str
    seconds: float
    answers: tuple[str, ...] = ("yes", "no")


@dataclass(frozen=True)
class Fact:
    value: str | None
    source: str
    detail: str = ""


@dataclass(frozen=True)
class Hypothesis:
    key: str
    category: str
    location: str
    predictions: dict[str, tuple[str, ...]]
    required: tuple[str, ...]
    origin: str = "profile"

    def signature(self):
        return (self.category, self.location, tuple(sorted((k, tuple(sorted(v))) for k, v in self.predictions.items())),
                tuple(sorted(self.required)))


@dataclass
class Budget:
    max_probes: int = 16
    max_api_calls: int = 32
    max_reruns: int = 2
    seconds: float = 120
    reserve_seconds: float = 3
    max_model_calls: int = 2
    max_tokens: int = 8192
    probes: int = field(default=0, init=False)
    api_calls: int = field(default=0, init=False)
    reruns: int = field(default=0, init=False)
    model_calls: int = field(default=0, init=False)
    charged_tokens: int = field(default=0, init=False)
    started: float = field(default_factory=time.monotonic, init=False, repr=False)

    def __post_init__(self):
        limits = (self.max_probes, self.max_api_calls, self.max_reruns, self.max_model_calls, self.max_tokens)
        if any(type(n) is not int or n < 0 for n in limits):
            raise ValueError("Counts in the budget must be nonnegative integers")
        if not all(math.isfinite(n) and n >= 0 for n in (self.seconds, self.reserve_seconds)):
            raise ValueError("Time bounds must be finite and nonnegative")

    def remaining(self, *, reserve=False):
        return max(0.0, self.seconds - (time.monotonic() - self.started) - (self.reserve_seconds if reserve else 0))

    def api(self):
        if self.api_calls >= self.max_api_calls or not self.remaining():
            raise Unavailable("GitHub API budget exhausted")
        self.api_calls += 1

    def usage(self):
        return {"probes": self.probes, "api_calls": self.api_calls, "verification_runs": self.reruns,
                "model_calls": self.model_calls, "charged_tokens": self.charged_tokens,
                "elapsed_seconds": round(time.monotonic() - self.started, 4)}


def hypothesis(key, category, location, predictions, required):
    return Hypothesis(key, category, location, {k: (v,) for k, v in predictions.items()}, tuple(required))


def investigate(*, context, probes, initial, read: Callable[[str], Fact], budget, policy="adaptive",
                expand=None, adviser=None, reserve=False):
    """Only scored operations call read(). An unavailable observation never excludes a hypothesis."""
    if policy not in {"adaptive", "fixed"}:
        raise ValueError("Unknown selection policy")
    specs = {p.key: p for p in probes}
    if len(specs) != len(probes) or any(not math.isfinite(p.seconds) or p.seconds <= 0 or not p.answers for p in probes):
        raise ValueError("Invalid probe specifications")
    memory, signatures, facts, trace = {}, set(), {}, []
    known_locations = {h.location for h in initial} | set(context.get("additional_locations", ()))

    def register(h):
        if (not h.required or len(set(h.required)) != len(h.required) or not set(h.required) <= h.predictions.keys()
                or h.location not in known_locations or h.category not in {"C1", "C2", "C3", "C4", "C5"}
                or any(k not in specs or not vs or not set(vs) <= set(specs[k].answers) for k, vs in h.predictions.items())):
            raise ValueError("Hypothesis is outside the profile vocabulary")
        if h.key in memory or h.signature() in signatures:
            return False
        memory[h.key] = h
        signatures.add(h.signature())
        return True

    for h in initial:
        register(h)
    advised_at = set()
    while True:
        if expand:
            for h in expand(facts):
                register(h)
        rejected = {k: [q for q, f in facts.items() if f.value is not None and q in h.predictions
                        and f.value not in h.predictions[q]] for k, h in memory.items()}
        active = [h for k, h in memory.items() if not rejected[k]]
        # Ask initially and once more after new evidence has contradicted every known explanation.
        if adviser and (not facts or not active) and tuple(facts) not in advised_at:
            advised_at.add(tuple(facts))
            request = {"context": context, "probes": {q: p.answers for q, p in specs.items()},
                       "locations": sorted(known_locations), "known": [asdict(h) for h in memory.values()],
                       "observations": {q: asdict(f) for q, f in facts.items()}}
            proposed, event = adviser.hypotheses(request, budget)
            added = []
            for h in proposed:
                try:
                    if register(h):
                        added.append(h.key)
                except ValueError:
                    event.setdefault("invalid", []).append(h.key)
            trace.append({"provider": event, "added": added})
            if added:
                continue
        winner = None
        if budget.remaining() <= 0:
            stop = "budget_exhausted"
            break
        if not active:
            stop = "no_supported_hypothesis"
            break
        if len(active) == 1 and all(q in facts and facts[q].value in active[0].predictions[q] for q in active[0].required):
            winner, stop = active[0], "confirmed"
            break
        candidates = []
        for p in probes:
            if p.key in facts:
                continue
            pairs = sum(set(a.predictions.get(p.key, p.answers)).isdisjoint(b.predictions.get(p.key, p.answers))
                        for a, b in combinations(active, 2))
            direct = any(p.key in h.required for h in active)
            if pairs or direct:
                candidates.append((p, pairs, direct))
        if not candidates:
            stop = "budget_exhausted" if any("budget exhausted" in f.detail for f in facts.values()) else "insufficient_evidence"
            break
        allowed = [c for c in candidates if c[0].seconds <= budget.remaining(reserve=reserve)]
        if budget.probes >= budget.max_probes or not allowed:
            stop = "budget_exhausted"
            break
        if policy == "adaptive":
            # Stable minimum preserves profile order for equal score and cost.
            chosen, pairs, _ = min(allowed, key=lambda c: (-c[1] / c[0].seconds, c[0].seconds))
        else:
            chosen, pairs, _ = allowed[0]
        started = time.monotonic()
        budget.probes += 1
        try:
            fact = read(chosen.key)
        except Unavailable as error:
            fact = Fact(None, chosen.key, str(error))
        if fact.value is not None and fact.value not in chosen.answers:
            raise ValueError(f"Invalid answer for {chosen.key}")
        facts[chosen.key] = fact
        trace.append({"probe": chosen.key, "before": [h.key for h in active], "separated_pairs": pairs,
                      "estimated_seconds": chosen.seconds, "score": pairs / chosen.seconds,
                      "alternatives": {p.key: n / p.seconds for p, n, _ in allowed},
                      "seconds": round(time.monotonic() - started, 5), "observation": asdict(fact)})
    return {"context": context, "policy": policy, "status": stop, "diagnosis": asdict(winner) if winner else None,
            "open": [h.key for h in active], "rejected": {k: v for k, v in rejected.items() if v},
            "hypotheses": [asdict(h) for h in memory.values()], "observations": {k: asdict(v) for k, v in facts.items()},
            "trace": trace}
