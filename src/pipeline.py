"""End-to-end pipeline orchestration.

Order of operations (and the safety precedence required by the assignment):

    safety guard  →  classifier  →  router/agent  →  streamed response

The safety guard is the *only* component that can short-circuit. The
classifier may include an informational safety verdict in its output; that
verdict is metadata only, never re-blocks.

Errors are translated into structured SSE error events. Stack traces never
reach the wire. A pipeline-level timeout caps the request — defended in the
README; long-running agents that exceed the budget are cancelled cleanly.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import AsyncIterator, Iterable, Optional

from src.agents.registry import get_agent_stream
from src.classifier import classify
from src.classifier.classifier import LLMCallable
from src.config import get_settings
from src.market_data import MarketDataProvider, get_default_provider
from src.models import (
    ClassifierOutput,
    Entities,
    QueryRequest,
    SafetyVerdict,
    UserContext,
)
from src.safety import check, BLOCK_MESSAGES
from src.session.memory import SessionStore, get_default_store

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SSE event helpers
# ---------------------------------------------------------------------------

def sse_event(event: str, data: dict) -> dict:
    """Shape that sse-starlette's EventSourceResponse expects."""
    return {"event": event, "data": json.dumps(data, default=str)}


def _history_for_classifier(session_turns: Iterable) -> list[dict]:
    """Project session turns into the dict shape the classifier consumes."""
    out: list[dict] = []
    for t in session_turns:
        if t.role != "user":
            continue
        out.append({
            "role": "user",
            "content": t.content,
            "agent": t.classifier.agent if t.classifier else None,
            "entities": t.classifier.entities.as_clean_dict() if t.classifier else {},
        })
    return out


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------

async def run_pipeline(
    request: QueryRequest,
    *,
    store: SessionStore | None = None,
    provider: MarketDataProvider | None = None,
    llm: LLMCallable | None = None,
) -> AsyncIterator[dict]:
    """Run the full pipeline as a generator of SSE-shaped events.

    Yields a sequence:
        - "session"   — the resolved session_id (so the client can keep using it)
        - "safety"    — verdict.dict (always emitted)
        - "blocked"   — only if blocked; pipeline ends here
        - "classifier"— classifier output
        - 0..N agent events (event/data passthroughs from the agent stream)
        - "done"      — terminal marker
        - "error"     — only on unhandled exceptions; carries a safe message
    """
    settings = get_settings()
    store = store or get_default_store()
    provider = provider or get_default_provider()

    started = time.perf_counter()
    session = store.get_or_create(request.session_id, request.user_id)
    yield sse_event("session", {"session_id": session.session_id, "user_id": session.user_id})

    # 1) SAFETY — synchronous, sub-millisecond. Blocks short-circuit the pipeline.
    verdict: SafetyVerdict = check(request.query)
    yield sse_event("safety", verdict.model_dump(exclude_none=True))
    if verdict.blocked:
        yield sse_event(
            "blocked",
            {
                "category": verdict.category,
                "message": verdict.message or BLOCK_MESSAGES.get(verdict.category or "fraud", ""),
                "matched_rule": verdict.matched_rule,
            },
        )
        store.append_user_turn(session.session_id, request.query, classifier=None)
        store.append_assistant_turn(session.session_id, verdict.message or "")
        yield sse_event("done", {"elapsed_ms": int((time.perf_counter() - started) * 1000)})
        return

    # 2) CLASSIFY — heuristic-first; LLM if available and confidence low.
    history = _history_for_classifier(session.turns)
    try:
        classifier_output: ClassifierOutput = await asyncio.wait_for(
            asyncio.to_thread(
                classify,
                request.query,
                llm=llm,
                history=history,
                use_llm=llm is not None,
            ),
            timeout=settings.classifier_timeout_s,
        )
    except asyncio.TimeoutError:
        logger.warning("Classifier timeout after %ss", settings.classifier_timeout_s)
        classifier_output = classify(request.query, history=history, use_llm=False)
        classifier_output = classifier_output.model_copy(update={"source": "fallback"})

    store.append_user_turn(session.session_id, request.query, classifier=classifier_output)
    yield sse_event(
        "classifier",
        {
            "intent": classifier_output.intent,
            "agent": classifier_output.agent,
            "entities": classifier_output.entities.as_clean_dict(),
            "safety_verdict_informational": classifier_output.safety_verdict_informational,
            "confidence": classifier_output.confidence,
            "source": classifier_output.source,
        },
    )

    # 3) ROUTE → STREAM AGENT
    user_ctx = request.user_context or UserContext(user_id=request.user_id)
    full_text_chunks: list[str] = []
    try:
        async for event in _bounded_stream(
            agent=classifier_output.agent,
            intent=classifier_output.intent,
            entities=classifier_output.entities,
            user=user_ctx,
            llm=llm,
            provider=provider,
            timeout=settings.agent_timeout_s,
        ):
            kind = event.get("event")
            data = event.get("data") or {}
            if kind == "summary_token":
                full_text_chunks.append(str(data.get("text", "")))
            yield sse_event(kind or "agent_event", data if isinstance(data, dict) else {"value": data})
    except asyncio.TimeoutError:
        yield sse_event(
            "error",
            {"code": "agent_timeout", "message": f"Agent exceeded {settings.agent_timeout_s}s budget"},
        )
        store.append_assistant_turn(session.session_id, "[agent timeout]")
        yield sse_event("done", {"elapsed_ms": int((time.perf_counter() - started) * 1000)})
        return
    except Exception as exc:  # noqa: BLE001
        logger.exception("Agent stream failed.")
        yield sse_event(
            "error",
            {"code": "agent_error", "message": "An internal error occurred. Please try again."},
        )
        store.append_assistant_turn(session.session_id, "[agent error]")
        yield sse_event("done", {"elapsed_ms": int((time.perf_counter() - started) * 1000)})
        return

    store.append_assistant_turn(session.session_id, "".join(full_text_chunks))
    yield sse_event("done", {"elapsed_ms": int((time.perf_counter() - started) * 1000)})


async def _bounded_stream(
    *,
    agent: str,
    intent: str,
    entities: Entities,
    user: UserContext,
    llm,
    provider,
    timeout: float,
) -> AsyncIterator[dict]:
    """Wrap the agent stream with a deadline. Yield events as they arrive.

    On timeout, raises asyncio.TimeoutError so the caller can emit a clean
    error event and close the SSE stream.
    """
    deadline = asyncio.get_event_loop().time() + timeout
    agen = get_agent_stream(
        agent=agent,
        intent=intent,
        entities=entities,
        user=user,
        llm=llm,
        provider=provider,
    )
    while True:
        remaining = deadline - asyncio.get_event_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError("agent_timeout")
        try:
            event = await asyncio.wait_for(agen.__anext__(), timeout=remaining)
        except StopAsyncIteration:
            return
        yield event
