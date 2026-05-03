"""Stub agents for routes we don't implement yet.

The router still resolves them so the spine works end-to-end. Each stub
returns a structured "not implemented" response with the classified intent
and entities — never a crash, never an error.
"""
from __future__ import annotations

from typing import Any, AsyncIterator

from src.agents.disclaimer import REGULATORY_DISCLAIMER
from src.models import AgentResponse, Entities


_AGENT_LABELS = {
    "market_research": "Market Research",
    "investment_strategy": "Investment Strategy",
    "financial_planning": "Financial Planning",
    "financial_calculator": "Financial Calculator",
    "risk_assessment": "Risk Assessment",
    "product_recommendation": "Product Recommendation",
    "predictive_analysis": "Predictive Analysis",
    "customer_support": "Customer Support",
    "general_query": "General Knowledge",
}


def _summary(agent_name: str, intent: str, entities: Entities) -> str:
    label = _AGENT_LABELS.get(agent_name, agent_name)
    ents = entities.as_clean_dict()
    if ents:
        ents_text = ", ".join(f"{k}={v}" for k, v in ents.items())
        return (
            f"I'd route this to the {label} agent (intent: {intent}; entities: {ents_text}). "
            f"That agent isn't implemented in this build — only Portfolio Health is wired up "
            f"end-to-end. Once it ships, the same query will produce a full response without "
            f"changing how you interact with me."
        )
    return (
        f"I'd route this to the {label} agent (intent: {intent}). That agent isn't "
        f"implemented in this build — only Portfolio Health is wired up end-to-end. "
        f"Once it ships, the same query will produce a full response without changing "
        f"how you interact with me."
    )


def run(
    *,
    agent: str,
    intent: str,
    entities: Entities,
    user: Any = None,  # noqa: ARG001 - some agents will need it
    llm: Any = None,   # noqa: ARG001
) -> dict[str, Any]:
    body = {
        "agent": agent,
        "intent": intent,
        "entities": entities.as_clean_dict(),
        "implemented": False,
        "message": _summary(agent, intent, entities),
    }
    return body


def to_agent_response(agent: str, intent: str, entities: Entities, body: dict[str, Any]) -> AgentResponse:
    return AgentResponse(
        agent=agent,  # type: ignore[arg-type]
        intent=intent,
        entities=entities,
        body=body,
        disclaimer=REGULATORY_DISCLAIMER,
        implemented=False,
    )


async def stream(
    *,
    agent: str,
    intent: str,
    entities: Entities,
    user: Any = None,
    llm: Any = None,
) -> AsyncIterator[dict[str, Any]]:
    body = run(agent=agent, intent=intent, entities=entities, user=user, llm=llm)
    yield {"event": "agent_started", "data": {"agent": agent, "intent": intent, "implemented": False}}
    yield {"event": "analysis_chunk", "data": {"section": "stub", "value": body}}
    text = body["message"]
    for word in text.split():
        yield {"event": "summary_token", "data": {"text": word + " "}}
    yield {
        "event": "agent_finished",
        "data": {"agent": agent, "body": body, "disclaimer": REGULATORY_DISCLAIMER},
    }
