from dataclasses import dataclass

import pytest

from ci_agent.selection import Fact, Probe, compare, confirmed, score, select


@dataclass(frozen=True)
class Version:
    key: str
    predictions: dict[str, tuple[str, ...]]
    required: tuple[str, ...]


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
def test_invalid_time_rejected(seconds):
    with pytest.raises(ValueError):
        Probe("invalid", seconds)


def test_overlapping_and_omitted_predictions_do_not_separate_pairs():
    versions = [
        Version("one", {"q": ("a", "b")}, ("q",)),
        Version("two", {"q": ("b", "c")}, ("q",)),
        Version("three", {"q": ("d",)}, ("q",)),
        Version("four", {"other": ("yes",)}, ("other",)),
    ]
    answers = ("a", "b", "c", "d")
    fast = score(Probe("q", 1, answers), versions)
    slow = score(Probe("q", 2, answers), versions)
    assert fast.separated_pairs == slow.separated_pairs == 2
    assert fast.score == 2 and slow.score == 1


def test_recheck_all_facts_when_a_new_version_arrives():
    h = Version("late", {"a": ("no",), "b": ("no",), "c": ("no",)}, ("a",))
    facts = {"a": Fact("no", "E1"), "b": Fact("yes", "E2"), "c": Fact("yes", "E3")}
    assert compare([h], facts) == ([], {"late": ["b", "c"]})
    assert not confirmed(h, facts)


@pytest.mark.parametrize("answer", ["yes", "no", None])
def test_required_observation_after_last_separating_probe(answer):
    probes = [Probe("q0", 1), Probe("q2", 1), Probe("q1", 2)]
    first = Version("one", {"q0": ("no",), "q1": ("no",)}, ("q0", "q1"))
    second = Version("two", {"q0": ("no",), "q1": ("yes",), "q2": ("no",)}, ("q0", "q1", "q2"))
    facts = {"q0": Fact("no", "E1")}
    limits = dict(policy="adaptive", remaining_seconds=10, remaining_probes=5)

    active, rejected = compare([first, second], facts)
    decision = select(probes, active, facts, **limits)
    assert not rejected and decision.chosen.probe.key == "q1"
    assert {c.probe.key: c.score for c in decision.candidates} == {"q1": 0.5, "q2": 0}

    facts["q1"] = Fact("yes", "E2")
    active, rejected = compare([first, second], facts)
    assert active == [second] and rejected == {"one": ["q1"]}
    assert not confirmed(second, facts)
    check = select(probes, active, facts, **limits).chosen
    assert check.probe.key == "q2" and check.required and check.score == 0

    facts["q2"] = Fact(answer, "E3")
    active, rejected = compare([second], facts)
    assert rejected == ({"two": ["q2"]} if answer == "yes" else {})
    assert confirmed(second, facts) == (answer == "no")
    assert select(probes, active, facts, **limits).chosen is None


def test_policies_differ_only_in_order_and_ties_preserve_registry_order():
    probes = [Probe("slow", 2), Probe("z", 1), Probe("a", 1), Probe("z", 1)]
    versions = [
        Version("one", {"slow": ("no",), "z": ("yes",), "a": ("yes",)}, ("slow",)),
        Version("two", {"slow": ("yes",), "z": ("no",), "a": ("no",)}, ("slow",)),
        Version("three", {"slow": ("yes",)}, ("slow",)),
    ]
    adaptive = select(probes, versions, {}, policy="adaptive", remaining_seconds=2, remaining_probes=1)
    fixed = select(probes, versions, {}, policy="fixed", remaining_seconds=2, remaining_probes=1)
    assert adaptive.candidates == fixed.candidates
    assert [(c.probe.key, c.score) for c in adaptive.candidates] == [("slow", 1), ("z", 1), ("a", 1)]
    assert adaptive.chosen.probe.key == "z"
    assert fixed.chosen.probe.key == "slow"


@pytest.mark.parametrize("policy", ["adaptive", "fixed", "reserve"])
def test_eligibility_budget_and_reason_for_stopping(policy):
    keys = ("unavailable", "unknown", "expensive", "affordable", "optional")
    probes = [Probe(q, 4 if q == "expensive" else 1) for q in keys]
    h = Version("only", {q: ("yes",) for q in keys}, keys[:-1])
    facts = {"unknown": Fact(None, "E1")}
    limits = dict(policy=policy, unavailable={"unavailable"}, remaining_seconds=1)
    decision = select(probes, [h], facts, remaining_probes=1, **limits)
    assert [c.probe.key for c in decision.candidates] == ["affordable"]
    assert not decision.budget_exhausted

    exhausted = select(probes, [h], facts, remaining_probes=0, **limits)
    assert exhausted.chosen is None and exhausted.budget_exhausted
    facts["affordable"] = Fact("yes", "E2")
    assert select(probes, [h], facts, remaining_probes=1, **limits).budget_exhausted
    facts["expensive"] = Fact("yes", "E3")
    stopped = select(probes, [h], facts, remaining_probes=1, **limits)
    assert stopped.chosen is None and not stopped.budget_exhausted
    assert not confirmed(h, facts)


def test_reserve_changes_only_the_last_read_and_keeps_witness_requirements():
    versions = [
        Version("one", {"split": ("yes",), "direct": ("yes",)}, ("direct",)),
        Version("two", {"split": ("no",), "direct": ("no",)}, ("direct",)),
    ]
    probes = [Probe("split", 1), Probe("direct", 2)]

    def choose(policy, count, seconds=2):
        return select(probes, versions, {}, policy=policy, remaining_seconds=seconds, remaining_probes=count)

    assert choose("reserve", 2) == choose("adaptive", 2)
    adaptive, reserve = choose("adaptive", 1), choose("reserve", 1)
    assert reserve.candidates == adaptive.candidates
    assert adaptive.chosen.probe.key == "split"
    assert reserve.chosen.probe.key == "direct" and reserve.reserve_candidates == ("direct",)
    assert choose("reserve", 1, seconds=1) == choose("adaptive", 1, seconds=1)
    assert not confirmed(versions[0], {"direct": Fact(None, "E1")})


def test_reserve_ignores_unfinished_witnesses_and_rivals_with_missing_predictions():
    first = Version("one", {"split": ("yes",), "direct": ("no",), "prior": ("no",)}, ("direct", "prior"))
    second = Version("two", {"split": ("no",), "direct": ("yes",), "prior": ("no",)}, ("prior",))
    missing = Version("third", {"split": ("no",)}, ("split",))
    probes = [Probe("split", 1), Probe("direct", 2)]

    def reserve(versions, prior):
        return select(probes, versions, {"prior": Fact(prior, "E1")}, policy="reserve",
                      remaining_seconds=2, remaining_probes=1).reserve_candidates

    assert reserve([first, second], "no") == ("direct",)
    assert reserve([first, second], None) == ()
    assert reserve([first, second, missing], "no") == ()


def test_last_read_may_have_one_distinguishing_outcome_among_several():
    probe = Probe("check", 1, ("a", "b", "c"))
    versions = [Version("first", {"check": ("a", "b")}, ("check",)),
                Version("second", {"check": ("b", "c")}, ("check", "other"))]
    decision = select([probe], versions, {}, policy="reserve", remaining_seconds=1, remaining_probes=1)
    assert decision.reserve_candidates == ("check",)
    remaining, _ = compare(versions, {"check": Fact("b", "E1")})
    assert remaining == versions
