"""FastAPI app — the HTTP layer.

Single endpoint: POST /query streams Server-Sent Events.

Why one endpoint and not REST-per-agent? Because the assignment is
conversational. The router decides which agent runs based on the user's
words; the client doesn't need to know the taxonomy. Adding a new agent is
invisible to the client.

Why SSE instead of WebSockets? SSE is unidirectional, plays nicely with HTTP
proxies, doesn't need a custom client, and is exactly enough for token
streaming. WebSockets would solve a problem we don't have.
"""
from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from src.config import get_settings
from src.market_data import get_default_provider
from src.models import QueryRequest
from src.pipeline import run_pipeline, sse_event
from src.session.memory import get_default_store

logger = logging.getLogger(__name__)


app = FastAPI(
    title="Valura AI Microservice",
    version="0.1.0",
    description="The AI co-investor spine: safety guard → intent classifier → routed agent → SSE stream.",
)


# ---------------------------------------------------------------------------
# Production LLM callable
# ---------------------------------------------------------------------------

async def _async_llm_call(*, system: str, user: str, model: str, timeout: float) -> dict:
    from src.classifier.llm_client import call_classifier_llm

    return await call_classifier_llm(
        system_prompt=system,
        user_prompt=user,
        model=model,
        timeout=timeout,
    )


def _make_llm_callable():
    """Sync wrapper around the async classifier call.

    The classifier expects a synchronous callable (its mock is sync). We
    spawn a one-shot event loop or use asyncio.run-equivalent only when the
    classifier opts to call the LLM — which is rare given the heuristic.
    """
    settings = get_settings()
    if not settings.llm_available:
        return None

    import asyncio

    def _sync(*, system: str, user: str, model: str, timeout: float) -> dict:
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            # Caller is already inside an event loop — we're being invoked
            # from `asyncio.to_thread`, so a fresh loop is fine.
            return asyncio.run(_async_llm_call(system=system, user=user, model=model, timeout=timeout))
        return asyncio.run(_async_llm_call(system=system, user=user, model=model, timeout=timeout))

    return _sync


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {"status": "ok", "version": "0.1.0", "llm_available": get_settings().llm_available}


@app.post("/query")
async def query(req: QueryRequest, request: Request):
    """Streamed pipeline run. Returns text/event-stream."""
    store = get_default_store()
    provider = get_default_provider()
    llm = _make_llm_callable()

    async def event_generator() -> AsyncIterator[dict]:
        try:
            async for event in run_pipeline(req, store=store, provider=provider, llm=llm):
                if await request.is_disconnected():
                    logger.info("Client disconnected; stopping stream.")
                    return
                yield event
        except Exception:  # noqa: BLE001
            logger.exception("Unhandled error in pipeline.")
            yield sse_event(
                "error",
                {"code": "pipeline_error", "message": "An internal error occurred."},
            )

    return EventSourceResponse(event_generator(), ping=15)


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    """Defensive: never leak a stack trace."""
    logger.exception("Unhandled exception in handler.")
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "message": "An internal error occurred."},
    )
