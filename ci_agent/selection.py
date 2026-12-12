"""Pure evidence comparison and probe selection for algorithm 2.1.

Callers validate their own hypothesis vocabulary and supply canonical probe keys
in a stable order. No source or clock is consulted while comparing alternatives.
"""

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Protocol, TypeVar


@dataclass(frozen=True)
class Probe:
    key: str
    seconds: float
    answers: tuple[str, ...] = ("yes", "no")

    def __post_init__(self):
        if not math.isfinite(self.seconds) or self.seconds <= 0 or not self.answers:
            raise ValueError("Invalid probe specifications")


@dataclass(frozen=True)
class Fact:
    value: str | None
    source: str
    detail: str = ""


class HypothesisLike(Protocol):
    @property
    def key(self) -> str: ...

    @property
    def predictions(self) -> Mapping[str, Collection[str]]: ...

    @property
    def required(self) -> Collection[str]: ...


H = TypeVar("H", bound=HypothesisLike)


def _contradictions(h: HypothesisLike, facts: Mapping[str, Fact]) -> list[str]:
    return [q for q, f in facts.items() if f.value is not None and q in h.predictions
            and f.value not in h.predictions[q]]


def compare(hypotheses: Iterable[H], facts: Mapping[str, Fact]) -> tuple[list[H], dict[str, list[str]]]:
    """Recheck every hypothesis, including new ones, against the entire history."""
    active, rejected = [], {}
    for h in hypotheses:
        conflicts = _contradictions(h, facts)
        if conflicts:
            rejected[h.key] = conflicts
        else:
            active.append(h)
    return active, rejected


def confirmed(h: HypothesisLike, facts: Mapping[str, Fact]) -> bool:
    """An unknown observation neither refutes nor establishes a required prediction."""
    return bool(h.required) and not _contradictions(h, facts) and all(
        q in facts and facts[q].value is not None and facts[q].value in h.predictions[q]
        for q in h.required
    )


@dataclass(frozen=True)
class Candidate:
    probe: Probe
    separated_pairs: int
    required: bool

    @property
    def score(self) -> float:
        return self.separated_pairs / self.probe.seconds


def score(probe: Probe, active: Sequence[HypothesisLike]) -> Candidate:
    """An omitted prediction allows every substantive answer to this probe."""
    outcomes = [set(h.predictions.get(probe.key, probe.answers)) for h in active]
    pairs = sum(a.isdisjoint(b) for a, b in combinations(outcomes, 2))
    return Candidate(probe, pairs, any(probe.key in h.required for h in active))


@dataclass(frozen=True)
class Selection:
    chosen: Candidate | None
    candidates: tuple[Candidate, ...]
    budget_exhausted: bool


def select(probes: Iterable[Probe], active: Sequence[HypothesisLike], facts: Mapping[str, Fact], *,
           policy: str, remaining_seconds: float, remaining_probes: int,
           unavailable: Collection[str] = ()) -> Selection:
    """Select from the same eligible probes for both policies.

    remaining_seconds is the diagnostic allowance after any verification reserve.
    Facts include attempted but inconclusive reads. Unavailable keys denote sources
    already known to be inaccessible, without attempting another read.
    """
    if policy not in {"adaptive", "fixed"}:
        raise ValueError("Unknown selection policy")
    seen = set(facts).union(unavailable)
    candidates = []
    blocked = False
    for probe in probes:
        if probe.key in seen:
            continue
        seen.add(probe.key)
        candidate = score(probe, active)
        if not candidate.separated_pairs and not candidate.required:
            continue
        if remaining_probes <= 0 or probe.seconds > remaining_seconds:
            blocked = True
            continue
        candidates.append(candidate)
    if not candidates:
        return Selection(None, (), blocked)
    # Stable minimum keeps registry order on exact ties. Required observations
    # with zero score remain available after all separating probes are exhausted.
    chosen = (min(candidates, key=lambda c: (-c.score, c.probe.seconds))
              if policy == "adaptive" else candidates[0])
    return Selection(chosen, tuple(candidates), False)
