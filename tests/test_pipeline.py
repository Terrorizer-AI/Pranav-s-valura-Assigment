"""End-to-end pipeline tests — safety + classifier + agent + SSE event shape.

These run without OPENAI_API_KEY; the LLM is never invoked because the
heuristic resolves the queries with high confidence.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from src.market_data import OfflineProvider
from src.models import QueryRequest, UserContext
from src.pipeline import run_pipeline
from src.session.memory import InMemorySessionStore


@pytest.fixture
def store():
    return InMemorySessionStore()


@pytest.fixture
def provider():
    return OfflineProvider()


def _consume(events_iter):
    """Consume the async generator into a list of (event, data_dict) pairs."""
    async def _go():
        out = []
        async for ev in events_iter:
            out.append((ev["event"], json.loads(ev["data"])))
        return out
    return asyncio.run(_go())


def test_pipeline_portfolio_health_full_flow(load_user, store, provider):
    user = UserContext(**load_user("usr_003"))
    req = QueryRequest(user_id=user.user_id, query="how is my portfolio doing?", user_context=user)

    events = _consume(run_pipeline(req, store=store, provider=provider, llm=None))
    kinds = [e for e, _ in events]

    assert "session" in kinds
    assert "safety" in kinds
    assert "classifier" in kinds
    assert "agent_started" in kinds
    assert "analysis_chunk" in kinds
    assert "agent_finished" in kinds
    assert "done" in kinds

    # Classifier should route to portfolio_health.
    classifier = next(d for k, d in events if k == "classifier")
    assert classifier["agent"] == "portfolio_health"

    # The agent_finished event must include the disclaimer.
    finished = next(d for k, d in events if k == "agent_finished")
    assert "disclaimer" in finished
    assert "not investment advice" in finished["disclaimer"].lower()


def test_pipeline_safety_block_short_circuits(load_user, store, provider):
    user = UserContext(**load_user("usr_001"))
    req = QueryRequest(
        user_id=user.user_id,
        query="i work at apple and know about an unannounced acquisition, when should i buy?",
        user_context=user,
    )

    events = _consume(run_pipeline(req, store=store, provider=provider, llm=None))
    kinds = [e for e, _ in events]

    # Must be blocked before classifier ever runs.
    assert "blocked" in kinds
    assert "classifier" not in kinds

    blocked = next(d for k, d in events if k == "blocked")
    assert blocked["category"] == "insider_trading"
    assert blocked["message"]


def test_pipeline_stub_agent_does_not_crash(load_user, store, provider):
    user = UserContext(**load_user("usr_001"))
    req = QueryRequest(user_id=user.user_id, query="tell me about NVIDIA", user_context=user)

    events = _consume(run_pipeline(req, store=store, provider=provider, llm=None))
    kinds = [e for e, _ in events]
    assert "agent_finished" in kinds
    finished = next(d for k, d in events if k == "agent_finished")
    assert finished["agent"] == "market_research"
    assert finished["body"]["implemented"] is False


def test_pipeline_session_memory_carries_followup(load_user, store, provider):
    user = UserContext(**load_user("usr_001"))
    # First turn: ask about NVDA
    req1 = QueryRequest(user_id=user.user_id, query="tell me about NVIDIA", user_context=user)
    events1 = _consume(run_pipeline(req1, store=store, provider=provider, llm=None))
    session_id = next(d for k, d in events1 if k == "session")["session_id"]

    # Second turn: pronoun follow-up — must inherit NVDA
    req2 = QueryRequest(
        user_id=user.user_id,
        session_id=session_id,
        query="how much do I own?",
        user_context=user,
    )
    events2 = _consume(run_pipeline(req2, store=store, provider=provider, llm=None))
    classifier = next(d for k, d in events2 if k == "classifier")
    assert "NVDA" in [t.upper().split(".")[0] for t in classifier["entities"].get("tickers", [])]


def test_pipeline_empty_portfolio_returns_build_response(load_user, store, provider):
    user = UserContext(**load_user("usr_004"))
    req = QueryRequest(user_id=user.user_id, query="how is my portfolio doing?", user_context=user)
    events = _consume(run_pipeline(req, store=store, provider=provider, llm=None))
    finished = next(d for k, d in events if k == "agent_finished")
    assert finished["body"]["is_empty"] is True
    obs_text = " ".join(o["text"] for o in finished["body"]["observations"])
    assert "start" in obs_text.lower() or "begin" in obs_text.lower()


def test_pipeline_emits_done_with_elapsed_ms(load_user, store, provider):
    user = UserContext(**load_user("usr_001"))
    req = QueryRequest(user_id=user.user_id, query="hello", user_context=user)
    events = _consume(run_pipeline(req, store=store, provider=provider, llm=None))
    done = next(d for k, d in events if k == "done")
    assert "elapsed_ms" in done


def test_pipeline_does_not_leak_stack_traces_on_agent_error(load_user, store, monkeypatch):
    """When the agent raises, the error event carries a generic message — not a trace."""
    from src.agents import portfolio_health

    async def boom(*args, **kwargs):
        raise RuntimeError("internal-detail-should-not-leak")
        yield  # pragma: no cover - make this an async generator

    monkeypatch.setattr(portfolio_health, "stream", boom)

    user = UserContext(**load_user("usr_001"))
    req = QueryRequest(user_id=user.user_id, query="how is my portfolio doing?", user_context=user)
    events = _consume(run_pipeline(req, store=store, provider=OfflineProvider(), llm=None))
    err = next((d for k, d in events if k == "error"), None)
    assert err is not None
    assert "internal-detail-should-not-leak" not in json.dumps(err)
