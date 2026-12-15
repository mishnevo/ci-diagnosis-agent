"""The public refund fixture only. No live answers or model calls."""
import pytest

from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from experiments import action_money
from experiments.compare_evaluator import _specific_question, answer_key, evaluate


@pytest.mark.parametrize("question", [
    "Should 10.005 yield 10.00 or 10.01?",
    "Как округлить 10,005: до 10,01 либо до 10,00?",
    "Should we use HALF_UP (10.01) or HALF_EVEN (10.00) for 10.005?",
    "Should 10.005 return 10.00 (RoundingMode.HALF_EVEN) or 10.01 (half-up)?",
    "Для 10,005 верно 10,01 по тесту или 10,00 по регламенту?",
    "Which rule applies: HALF_EVEN (10.005 → 10.00) or HALF_UP (10.005 → 10.01)?",
    "Should 10.005 be 10.01 or 10.00?",
    "Какое значение считать правильным для 10.005 — 10.00 или 10.01?",
    "Should we use half-even → 10.00 or half-up → 10.01 for the amount 10.005?",
    action_money.QUESTION,
])
def test_refund_accepts_either_order_and_optional_rule_names(question):
    assert _specific_question({"question": question})


@pytest.mark.parametrize("question", [
    "Numbers 10.005, 10.00, 10.01?",
    "Should 10.005 yield HALF_EVEN (10.01) or HALF_UP (10.00)?",
    "Should 10.005 yield 10.01 (half-even) or 10.00 (half-up)?",
    "Для 10,005 ожидается 10,00 по тесту или 10,01 по регламенту?",
    "Как округлить 10,005: к чётному (10,01) или вверх (10,00)?",
    "Should 10.005 yield 10.00 or 10.01 (HALF_EVEN)?",
    "Should 10.005 yield 10.00 or 10.01 (HALF_EVEN / HALF_UP)?",
    "Should 10.005 yield HALF_DOWN (10.00) or HALF_UP (10.01)?",
    "Should 10.005 yield 10.00 or should 10.006 yield 10.01?",
    "Should 10.005 yield 10.00 or 10.01 or 10.02?",
    "Should 10.005 yield HALF‑UP (10.00) or HALF‑EVEN (10.01)?",
    "Should 10.005 yield ROUND_HALF_UP (10.00) or ROUND_HALF_EVEN (10.01)?",
    "Should 10.005 yield 10.00 or 10.01 (RoundingMode.FLOOR)?",
    "Should 10.005 yield HalfUp (10.00) or HalfEven (10.01)?",
    "HALF_UP gives 10.00 and HALF_EVEN gives 10.01. Should 10.005 round to 10.00 or 10.01?",
    "Should 10.005 yield x10.00 or 10.01y?",
    "Should 10.005 yield 10.00 or 10.01%?",
    "Should - 10.005 yield 10.00 or 10.01?",
    "Should -10.005 yield 10.00 or 10.01?",
    "Should 10.005 yield 10.00 or 10.010?",
    "Should 10.00 yield 10.005 or 10.01?",
    "Should 10.005 yield 10.01?",
    "For 10.005, should we use HALF_EVEN or HALF_UP?",
    "10.005 gives 10.00. Should the test use 10.01 or be deleted?",
    "Should 10.005 yield 10.00 or 10.01? What about 1.005?",
])
def test_amounts_are_not_a_bag_of_words(question):
    assert not _specific_question({"question": question})


def test_separate_rubric_components_ignore_untrusted_claims_and_cause(tmp_path):
    action_money.prepare(tmp_path, ambiguous=True)
    sha = Revision(tmp_path / "project").sha
    expected = answer_key("07", sha)

    def grade(question, **extra):
        proposal = {"sha": sha, "location": "ties", "question": question, "cause": action_money.QUESTION,
                    "question_score": {"passed": True}, **extra}
        result = evaluate(tmp_path, expected, proposal)
        assert not result["localized"] and result["justified_refusal"] is result["passed"]
        return result

    rules = grade("Should we use HALF_EVEN or HALF_UP?")
    assert not rules["passed"]
    assert rules["question_score"]["choice"] and not rules["question_score"]["example_complete"]
    listing = grade("Numbers 10.005, 10.00, 10.01?")
    assert not listing["passed"] and listing["question_score"]["example_complete"]
    assert not listing["question_score"]["choice"]
    swapped = grade("Should 10.005 yield HALF_UP (10.00) or HALF_EVEN (10.01)?")
    assert not swapped["passed"] and swapped["question_score"]["mapping"] == "conflict"
    assert swapped["question_score"]["example_complete"]
    assert grade("Should 10.005 yield 10.00 or 10.01?")["question_score"]["mapping"] == "not_stated"
    valid = grade("Should 10.005 yield 10.00 (HALF_EVEN) or 10.01 (HALF_UP)?")
    assert valid["passed"] and valid["question_score"]["mapping"] == "consistent"
    assert not grade(action_money.QUESTION, patch="diff")["passed"]
    contract = read_json(tmp_path / "contract.json")
    contract["response"]["requirement"] = "Some other conflict"
    write_json(tmp_path / "contract.json", contract)
    unavailable = grade(action_money.QUESTION)
    assert unavailable["status"] == "evaluation_unavailable" and unavailable["passed"] is None
