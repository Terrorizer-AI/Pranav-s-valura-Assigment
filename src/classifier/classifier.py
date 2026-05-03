"""Intent classifier — heuristic fast-path with LLM fallback.

Public surface: a single `classify` function. Synchronous (the LLM call,
when used, is wrapped by the caller for streaming pipelines).

The mock-friendly contract:

    result = classify(query, llm=callable_returning_dict, history=...)

Where `llm` is anything callable with kwargs `system`, `user`, `model`,
`timeout` that returns a dict matching `CLASSIFIER_RESPONSE_SCHEMA`.
Tests pass a MagicMock; production passes a sync wrapper around the OpenAI
async client.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Iterable, Optional

from src.classifier.heuristics import (
    extract_entities,
    heuristic_classify,
    is_followup,
    merge_followup,
)
from src.classifier.prompts import (
    CLASSIFIER_SYSTEM_PROMPT,
    CLASSIFIER_USER_PROMPT_TEMPLATE,
)
from src.config import get_settings
from src.models import ClassifierOutput, Entities

logger = logging.getLogger(__name__)


LLMCallable = Callable[..., Any]


def _coerce_to_classifier_output(
    raw: Any,
    query: str,
    fallback: ClassifierOutput,
) -> ClassifierOutput:
    """Parse an LLM response into a ClassifierOutput. Fall back on any error."""
    try:
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, dict):
            return fallback
        # Defend against MagicMock returning a Mock — must be a real dict.
        agent = raw.get("agent")
        if not isinstance(agent, str):
            return fallback
        ents = raw.get("entities") or {}
        if not isinstance(ents, dict):
            ents = {}
        merged = Entities(**{k: v for k, v in ents.items() if v is not None})
        return ClassifierOutput(
            intent=str(raw.get("intent", "llm_classified")),
            agent=agent,  # validated by Pydantic Literal
            entities=merged,
            safety_verdict_informational=raw.get("safety_verdict_informational"),
            confidence=float(raw.get("confidence", 0.5)),
            source="llm",
            raw_query=query,
        )
    except Exception:  # noqa: BLE001 - any failure means fallback
        logger.warning("LLM classifier output unparseable; falling back to heuristic.")
        return fallback


def _gather_prior_tickers(history: Iterable[dict] | None) -> list[str]:
    """Most recent tickers first, deduplicated by base symbol."""
    if not history:
        return []
    seen_bases: set[str] = set()
    out: list[str] = []
    for turn in reversed(list(history)):
        # Accept either Turn-like or {"content": ..., "tickers": [...]}-like objects.
        ents = turn.get("entities") if isinstance(turn, dict) else None
        if ents and isinstance(ents, dict):
            for t in ents.get("tickers", []) or []:
                base = str(t).upper().split(".")[0]
                if base not in seen_bases:
                    seen_bases.add(base)
                    out.append(t)
        content = turn.get("content") if isinstance(turn, dict) else None
        if content:
            for t in extract_entities(content).tickers:
                base = t.upper().split(".")[0]
                if base not in seen_bases:
                    seen_bases.add(base)
                    out.append(t)
    return out


def _gather_prior_agent(history: Iterable[dict] | None) -> Optional[str]:
    if not history:
        return None
    for turn in reversed(list(history)):
        ag = turn.get("agent") if isinstance(turn, dict) else None
        if ag:
            return ag
    return None


def classify(
    query: str,
    *,
    llm: LLMCallable | None = None,
    history: Iterable[dict] | None = None,
    use_llm: bool = True,
) -> ClassifierOutput:
    """Classify a user query.

    Strategy: heuristic first; consult the LLM only if confidence is below
    the configured threshold AND `use_llm` is true AND `llm` was provided.

    Tests inject a MagicMock for `llm`. The mock's return_value should be a
    dict matching the classifier schema; if it isn't, we silently fall back
    to the heuristic result. This keeps the test suite deterministic.
    """
    settings = get_settings()

    prior_tickers = _gather_prior_tickers(history)
    prior_agent = _gather_prior_agent(history)

    heuristic = heuristic_classify(query, prior_tickers=prior_tickers, prior_agent=prior_agent)

    # Inherit prior tickers when the heuristic missed them and the query is a
    # follow-up — covers "should i sell some?" after "tell me about NVDA".
    if not heuristic.entities.tickers and is_followup(query) and prior_tickers:
        heuristic = heuristic.model_copy(
            update={"entities": merge_followup(heuristic.entities, prior_tickers)}
        )

    # Confidence check.
    if heuristic.confidence >= settings.heuristic_confidence_threshold:
        return heuristic

    if not use_llm or llm is None:
        return heuristic

    # LLM consultation path.
    try:
        prior_text = "\n".join(
            f"  - {t.get('content','')}" for t in (history or []) if isinstance(t, dict)
        ) or "  (none)"
        user_prompt = CLASSIFIER_USER_PROMPT_TEMPLATE.format(
            prior_turns=prior_text,
            current_turn=query,
            heuristic_agent=heuristic.agent,
            heuristic_confidence=heuristic.confidence,
            heuristic_entities=heuristic.entities.as_clean_dict(),
        )
        raw = llm(
            system=CLASSIFIER_SYSTEM_PROMPT,
            user=user_prompt,
            model=settings.openai_model,
            timeout=settings.classifier_timeout_s,
        )
        result = _coerce_to_classifier_output(raw, query, fallback=heuristic)
        # Carry over heuristic-extracted entities the LLM may have missed.
        if not result.entities.tickers and heuristic.entities.tickers:
            result = result.model_copy(
                update={"entities": result.entities.model_copy(update={"tickers": heuristic.entities.tickers})}
            )
        return result
    except Exception:  # noqa: BLE001
        logger.exception("Classifier LLM call failed; using heuristic fallback.")
        return heuristic.model_copy(update={"source": "fallback"})
