"""Check the clarification example as actually sent to the model, without a provider."""
import json
from unittest.mock import Mock

import pytest

from ci_agent.adviser import Adviser
from ci_agent.investigation import Budget
from ci_agent.outcome_review import non_edit


PACKET = {"locations": ["calendar", "app/week.py"]}


def clarification(**context):
    transport = Mock(spec=["complete"])
    transport.complete.return_value = ({"kind": "stop", "reason": "No information"}, 10)
    incident = {"objective": "respond", "response": {"disputed": True}, **context}
    Adviser(transport).ask("open", {"incident": incident}, Budget())
    prompt = transport.complete.call_args.args[0][0]["content"]
    examples = [json.loads(line) for line in prompt.splitlines() if line.startswith("{")]
    question, = [e for e in examples if e.get("kind") == "clarify"]
    return question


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
