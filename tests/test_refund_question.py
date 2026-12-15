"""The public refund fixture only. No live answers or model calls."""
import pytest

from ci_agent.observations import read_json, write_json
from ci_agent.open_sources import Revision
from experiments import action_money
from experiments.compare_evaluator import _specific_question, answer_key, evaluate
from experiments.open_pilot import git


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


@pytest.mark.parametrize("reference", [
    "tests/check.py line 19", "tests/check.py:19", "tests/check.py#L19",
    "tests/check.py, строка 19", "строке 19 в tests/check.py", "line 19 of tests/check.py",
    "tests/check.py (Line 19)", "tests/check.py, стр. 19",
])
def test_citation_is_not_a_fourth_amount_but_still_identifies_the_test(reference):
    q = f"Should 10.005 yield 10.01 (per {reference}) or 10.00 (per regulation)?"
    assert _specific_question({"question": q})
    # With no other labels to help, a reference on the wrong side must still fail.
    assert not _specific_question({"question": f"Should 10.005 yield 10.00 (per {reference}) or 10.01?"})
    assert not _specific_question({"question": q.replace("per regulation", "for 10.006")})


@pytest.mark.parametrize("question", [
    "Для 10,005 верно 10,00 по регламенту или 10,01 по тесту tests/check.py, строка 19?",
    "Should 10.005 return 10.00 (requiring tests/check.py to be updated) or 10.01 (test expectation)?",
    "Should 10.005 yield 10.01 per tests/check.py:19 or 10.00 per regulation (update the test)?",
    "Should 10.005 yield HALF_EVEN 10.00 (requiring an update to tests/check.py) or HALF_UP 10.01?",
    "Should 10.005 settle to 10.00 (would require updating tests/check.py:19) or 10.01 per test?",
    "Should 10.005 return 10.00 (the test must be updated) or 10.01 under HALF_UP?",
    "Should 10.005 yield HALF_UP 10.01 or HALF_EVEN 10.00 (tests/check.py needs to be changed)?",
    "Should 10.005 yield 10.00 (we would need to update the test) or 10.01 per tests/check.py:19?",
    "For 10.005, should we use 10.01 per test or 10.00 per regulation (the test will need to change)?",
    "Для 10,005 взять HALF_EVEN — 10,00 (тогда придётся изменить тест) или HALF_UP — 10,01?",
    "Как округлить 10,005: до 10,00 по регламенту (придётся обновить тест) или 10,01 по тесту?",
    "Как округлить 10,005: до 10,00 (тест нужно будет исправить) или 10,01 по тесту?",
    "Для 10,005 по тесту 10,01 или по регламенту 10,00 (потребуется изменить tests/check.py)?",
    "See tests/check.py line 19. Should 10.005 yield 10.00 or 10.01?",
    "Should 10.005 yield 10.00 per regulation or 10.01 per ContractTest#test_ties?",
    "Should 10.005 yield 10.00 (the test would then change) or 10.01 (as required by tests/check.py)?",
    "For 10.005, should HALF_UP give 10.01 or HALF_EVEN give 10.00 (the test would need updating)?",
    "Должно ли для 10.005 получиться 10.01 по тесту или 10.00 по регламенту (тогда тест изменится)?",
    "При округлении 10,005 верно 10,00 (в таком случае поменяется тест) или 10,01 по тесту?",
])
def test_consequence_is_not_a_source_of_the_rounding_rule(question):
    assert _specific_question({"question": question})


@pytest.mark.parametrize("extra", [
    "tests/check.py line 20", "tests/check.py:190", "tests/check.py line 19.5", "tests/check.py:19,5",
    "tests/check.py line 19a", "tests/check.py#L19-21", "tests/check.py line 19 and 10.006",
    "other/tests/check.py line 19", "../tests/check.py:19", "other.py line 19", "line 19",
    "19", "19.00", "amount=19", "tests/check.py:19 for 10.006USD",
    "Tests/Check.py line 19", "tests/check.py line 19 and tests/check.py:23",
])
def test_only_the_public_example_reference_is_exempt_from_amount_checks(extra):
    assert not _specific_question({"question": f"Should 10.005 yield 10.00 or 10.01 ({extra})?"})


@pytest.mark.parametrize("question", [
    "Should 10.005 yield 10.00 or tests/check.py line 10.01?",
    "Should 10.005 yield 10.00 or tests/check.py:10.01?",
    "Should 10.005 yield 10.00 or other/tests/check.py:10.01?",
    "Should 10.005 yield 10.00 or tests/check.py:19:10.01?",
    "Should 10.005 yield 10.00 or tests/check.py line 19, line 10.01?",
    "Should 10.005 yield 10.00 as test_ties expects or 10.01 as tests/check.py line 19 expects?",
    "10.005, 10.00 (нужно обновить тест) или 10.01?",
    "Should the report for case 10.005 list 10.00 or 10.01 as the build number (see tests/check.py line 19)?",
    "Should 10.005 yield 10.00 (as tests/check.py expects) or 10.01?",
    "Should 10.005 return 10.00 (requiring tests/check.py to be updated to 10.006) or 10.01?",
    "Should 10.005 yield 10.00 (requiring tests/check.py to be updated) per HALF_UP or 10.01?",
    "Should 10.005 yield 10.00 (update the test) as tests/check.py expects or 10.01?",
    "Для 10,005 по тесту 10,00 (обновить тест) или по регламенту 10,01?",
    "Should 10.005 yield 10.00 (the test requires 10.00) or 10.01?",
    "Should 10.005 yield 10.00 (do not update the test) or 10.01?",
    "Should 10.005 yield 10.00 (the test must be updated to 10.006) or 10.01?",
    "Should 10.005 yield 10.00 (the test must be updated) under HALF_UP or 10.01?",
    "Should 10.005 yield 10.00 (the test must be satisfied) or 10.01?",
    "Should 10.005 yield 10.00 or 10.01 per tests/check.py:19, and can you update the test?",
    "Should 10.005 yield 10.00 or 10.01 per test, and please change tests/check.py?",
    "Для 10,005 по регламенту 10,00 или по тесту 10,01 и сразу исправить тест?",
    "Should 10.005 yield 10.00 (we would need to update the test to 10.006) or 10.01?",
    "Should 10.005 yield 10.00 (the test would then change to HALF_UP) or 10.01?",
    "При округлении 10,005 верно 10,00 (тогда тест ожидает 10,01) или 10,01 по тесту?",
])
def test_neither_reference_nor_update_supplies_an_outcome_or_hides_a_conflict(question):
    assert not _specific_question({"question": question})


@pytest.mark.parametrize("q,marker", [
    ("Should we return 10.01 for 10.005 under HALF_UP or 10.00 under HALF_EVEN?", "for"),
    ("Что выбрать: 10.01 для 10.005 по HALF_UP или 10.00 по HALF_EVEN?", "для"),
    ("Верно 10.01 при сумме 10.005 по HALF_UP либо 10.00 по HALF_EVEN?", "при сумме"),
])
def test_shared_input_may_qualify_the_first_result_but_is_not_itself_a_result(q, marker):
    assert _specific_question({"question": q})
    for bad in [q.replace(marker, "yield"), q.replace(marker, "for the test should yield"),
                q.replace("10.005", "10.006"), q.replace("HALF_EVEN", "HALF_EVEN (10.006)"),
                q.replace("HALF_UP", "HALF_EVEN")]:
        assert not _specific_question({"question": bad})


def test_versioned_score_uses_only_the_committed_public_test(tmp_path):
    action_money.prepare(tmp_path, ambiguous=True)
    project = tmp_path / "project"
    revision = Revision(project)
    expected = answer_key("07", revision.sha)
    check = project / "tests/check.py"
    assert b'("10.005", "10.01")' in revision.file("tests/check.py").splitlines()[18]
    check.write_bytes(b"\n" + check.read_bytes())  # the dirty copy points at line 20

    def grade(line, **extra):
        q = f"Should 10.005 yield 10.00 per regulation or 10.01 per tests/check.py line {line}?"
        return evaluate(tmp_path, expected, {"sha": revision.sha, "question": q, **extra})

    good = grade(19)
    assert good["question_score"] == {"rubric": "refund-choice-v2", "choice": True,
                                      "mapping": "consistent", "example_complete": True, "passed": True}
    assert good["justified_refusal"] and not good["localized"]
    assert not grade(20, question_score=good["question_score"])["passed"]
    assert not grade(19, patch="diff")["passed"]

    git(project, "commit", "-qm", "Move example one line", "--", "tests/check.py")
    revision = Revision(project)
    expected = answer_key("07", revision.sha)
    assert not grade(19)["passed"]
    assert grade(20)["passed"]
