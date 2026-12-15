"""Check the clarification example as actually sent to the model, without a provider."""
import json
from unittest.mock import Mock

import pytest

from ci_agent.adviser import Adviser
from ci_agent.investigation import Budget
from ci_agent.outcome_review import non_edit, review_context


PACKET = {"locations": ["calendar", "app/week.py"]}


def messages(phase, packet):
    transport = Mock(spec=["complete"])
    transport.complete.return_value = ({"kind": "stop", "reason": "No information"}, 10)
    Adviser(transport).ask(phase, packet, Budget())
    return [message["content"] for message in transport.complete.call_args.args[0]]


def respond(**context):
    incident = {"objective": "respond", "response": {"disputed": True}, **context}
    return messages("open", {"incident": incident})


def clarification(**context):
    prompt, _ = respond(**context)
    examples = [json.loads(line) for line in prompt.splitlines() if line.startswith("{")]
    question, = [e for e in examples if e.get("kind") == "clarify"]
    return question


def test_same_question_instructions_for_oneshot_model_and_both_planner_reviews():
    single, packet = messages("oneshot", PACKET)
    assert json.loads(packet) == PACKET
    start = single.index("For a disputed")
    instruction = single[start:single.index('\n{"location"', start)]
    assert "ask ONE question" in instruction
    assert "Should <input> yield <first outcome> or <second outcome>?" in instruction
    assert "observed input and both concrete outcomes in the question" in instruction
    assert "pair each with its actual result" in instruction
    paths = [respond(comparison=PACKET)]
    for terminal in (False, True):
        review = review_context([], terminal=terminal, comparison=True)
        paths.append(respond(comparison=PACKET, matched_evidence=review))
    for system, user in [(single, packet), *paths]:
        assert system.count(instruction) == 1
        assert instruction not in user and "BOTH alternatives" not in user and "ask which concrete outcome" not in user
        assert all(value not in system + user for value in ("10.005", "10.00", "10.01", "HALF_EVEN", "HALF_UP"))
    assert "Only clarify or stop" in paths[-1][1]
    assert instruction not in respond()[0]
    assert "BOTH alternatives" in review_context([], terminal=True)["instruction"]


@pytest.mark.parametrize("extra", [{}, {"matched_evidence": {"clarification_only": True}}])
def test_comparison_clarification_example_matches_the_validator(extra):
    example = clarification(comparison=PACKET, **extra)
    assert isinstance(example["location"], str) and example["location"]
    example["location"] = PACKET["locations"][1]
    assert non_edit(example, {}, PACKET)["location"] == "app/week.py"


@pytest.mark.parametrize("fields", [{}, {"location": "unknown.py"}])
def test_comparison_clarification_still_rejects_missing_or_invented_locations(fields):
    ordinary = clarification()
    assert "location" not in ordinary
    with pytest.raises(ValueError, match="exact location"):
        non_edit(ordinary | fields, {}, PACKET)
