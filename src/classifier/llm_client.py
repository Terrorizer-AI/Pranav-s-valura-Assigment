"""Thin OpenAI wrapper for the classifier and the streaming agents.

Why thin: production code shouldn't sprinkle openai imports everywhere — one
chokepoint to swap providers, mock in tests, add retries, instrument cost.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Callable, Optional

logger = logging.getLogger(__name__)


def _get_async_client():  # pragma: no cover - thin wrapper, exercised in integration only
    """Lazy-import the OpenAI async client. Avoids hard dependency at test time."""
    from openai import AsyncOpenAI  # noqa: WPS433
    from src.config import get_settings

    settings = get_settings()
    return AsyncOpenAI(api_key=settings.openai_api_key)


# ---------------------------------------------------------------------------
# Classifier — single non-streaming JSON call
# ---------------------------------------------------------------------------

CLASSIFIER_RESPONSE_SCHEMA: dict[str, Any] = {
    "name": "classify_query",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "intent": {"type": "string"},
            "agent": {
                "type": "string",
                "enum": [
                    "portfolio_health",
                    "market_research",
                    "investment_strategy",
                    "financial_planning",
                    "financial_calculator",
                    "risk_assessment",
                    "product_recommendation",
                    "predictive_analysis",
                    "customer_support",
                    "general_query",
                ],
            },
            "entities": {
                "type": "object",
                "additionalProperties": True,
                "properties": {
                    "tickers": {"type": "array", "items": {"type": "string"}},
                    "topics": {"type": "array", "items": {"type": "string"}},
                    "sectors": {"type": "array", "items": {"type": "string"}},
                    "amount": {"type": ["number", "null"]},
                    "rate": {"type": ["number", "null"]},
                    "period_years": {"type": ["integer", "null"]},
                    "currency": {"type": ["string", "null"]},
                    "frequency": {"type": ["string", "null"]},
                    "horizon": {"type": ["string", "null"]},
                    "time_period": {"type": ["string", "null"]},
                    "index": {"type": ["string", "null"]},
                    "action": {"type": ["string", "null"]},
                    "goal": {"type": ["string", "null"]},
                },
            },
            "safety_verdict_informational": {"type": ["string", "null"]},
            "confidence": {"type": "number"},
        },
        "required": ["intent", "agent", "entities", "confidence"],
    },
    "strict": False,
}


async def call_classifier_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str,
    timeout: float,
    client: Optional[Any] = None,
) -> dict[str, Any]:
    """Make the structured classifier call. Raises on transport / parse errors.

    Caller is responsible for catching and falling back to the heuristic.
    """
    aclient = client or _get_async_client()
    response = await aclient.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        timeout=timeout,
        temperature=0.0,
    )
    content = response.choices[0].message.content or "{}"
    return json.loads(content)


# ---------------------------------------------------------------------------
# Streaming completion — used by Portfolio Health and stub agents to stream
# the human-readable summary token-by-token.
# ---------------------------------------------------------------------------

async def stream_completion(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str,
    timeout: float,
    client: Optional[Any] = None,
) -> AsyncIterator[str]:
    """Yield text chunks as they arrive. Caller wraps in SSE frames."""
    aclient = client or _get_async_client()
    stream = await aclient.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        stream=True,
        timeout=timeout,
        temperature=0.2,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


# ---------------------------------------------------------------------------
# Test-friendly synchronous LLM type
# ---------------------------------------------------------------------------

LLMCallable = Callable[..., dict[str, Any]]
"""Callable signature for the classifier's LLM dependency.

Tests inject a MagicMock with `return_value` set to the expected dict.
Production wraps `call_classifier_llm` via `make_default_llm_callable`.
"""
