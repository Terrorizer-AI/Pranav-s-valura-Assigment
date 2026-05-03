"""Conversation-aware classifier tests.

Loads each conversation fixture and asserts the classifier can:
  - resolve follow-up references to prior tickers
  - switch context cleanly when the topic changes
  - tolerate typos and short forms
"""
from __future__ import annotations

import pytest

from src.classifier import classify
from tests.matchers import matches_entities


def _history(prior_turns):
    return [{"role": "user", "content": p} for p in prior_turns]


# Treat portfolio_query as an alias for portfolio_health since it isn't in the
# canonical taxonomy. The fixture references portfolio_query in one place.
_AGENT_ALIASES = {"portfolio_query": "portfolio_health"}


def _assert_agent(actual: str, expected: str, case_id: str) -> None:
    expected_canonical = _AGENT_ALIASES.get(expected, expected)
    assert actual == expected_canonical, (
        f"[{case_id}] expected agent {expected_canonical} (alias of {expected}), got {actual}"
    )


def test_followup_session(conversation_test_cases, mock_llm):
    cases = conversation_test_cases("follow_up_session")
    for case in cases:
        history = _history(case.get("prior_user_turns", []))
        result = classify(case["current_user_turn"], llm=mock_llm, history=history)
        _assert_agent(result.agent, case["expected"]["agent"], case["case_id"])
        ok, missing = matches_entities(result.entities.model_dump(), case["expected"].get("entities", {}))
        assert ok, (
            f"[{case['case_id']}] missing entity field: {missing}; "
            f"got={result.entities.as_clean_dict()} expected={case['expected'].get('entities')}"
        )


def test_multi_intent_session(conversation_test_cases, mock_llm):
    cases = conversation_test_cases("multi_intent_session")
    for case in cases:
        history = _history(case.get("prior_user_turns", []))
        result = classify(case["current_user_turn"], llm=mock_llm, history=history)
        _assert_agent(result.agent, case["expected"]["agent"], case["case_id"])
        ok, missing = matches_entities(result.entities.model_dump(), case["expected"].get("entities", {}))
        assert ok, (
            f"[{case['case_id']}] missing entity field: {missing}; "
            f"got={result.entities.as_clean_dict()} expected={case['expected'].get('entities')}"
        )


def test_ambiguous_session(conversation_test_cases, mock_llm):
    """Ambiguous fixtures permit one or two reasonable answers per case;
    we accept the documented fallback set."""
    cases = conversation_test_cases("ambiguous_session")
    # amb_03 explicitly allows clarification OR resolution from session — we
    # accept either general_query or market_research.
    permissive_cases = {
        "amb_03": {"general_query", "market_research"},
    }
    for case in cases:
        history = _history(case.get("prior_user_turns", []))
        result = classify(case["current_user_turn"], llm=mock_llm, history=history)
        cid = case["case_id"]
        if cid in permissive_cases:
            assert result.agent in permissive_cases[cid], (
                f"[{cid}] {result.agent} not in {permissive_cases[cid]}"
            )
        else:
            _assert_agent(result.agent, case["expected"]["agent"], cid)
