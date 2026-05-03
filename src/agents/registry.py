"""Agent registry — the only thing the pipeline depends on.

Adding a new agent: implement a `stream(...)` async generator + `run(...)`
sync function in `src/agents/<name>.py`, register it here. The pipeline
doesn't need to know.
"""
from __future__ import annotations

from typing import AsyncIterator, Callable

from src.agents import portfolio_health, stub
from src.models import Entities, UserContext


# A streamer signature that all agents share.
AgentStreamer = Callable[..., AsyncIterator[dict]]


# Implemented agents map intent_classification.json:agent_taxonomy → streamer.
# Anything missing here falls through to the stub.
AGENT_REGISTRY: dict[str, AgentStreamer] = {
    "portfolio_health": portfolio_health.stream,
}


async def get_agent_stream(
    agent: str,
    *,
    intent: str,
    entities: Entities,
    user: UserContext | None,
    llm=None,
    provider=None,
) -> AsyncIterator[dict]:
    """Resolve an agent by name and start its stream.

    Resolves the streamer attribute at *call time* (not import time) so
    monkey-patching `portfolio_health.stream` in tests takes effect.
    """
    if agent in AGENT_REGISTRY:
        # Re-resolve from the module to pick up monkey-patches.
        if agent == "portfolio_health":
            stream_fn = portfolio_health.stream
            async for event in stream_fn(
                user=user or UserContext(user_id="anonymous"),
                intent=intent,
                entities=entities,
                llm=llm,
                provider=provider,
            ):
                yield event
            return

    # Fall through to stub for everything else.
    async for event in stub.stream(
        agent=agent,
        intent=intent,
        entities=entities,
        user=user,
        llm=llm,
    ):
        yield event


def get_agent(agent: str) -> AgentStreamer | None:
    """Return the streamer or None if unimplemented."""
    return AGENT_REGISTRY.get(agent)


def is_implemented(agent: str) -> bool:
    return agent in AGENT_REGISTRY
