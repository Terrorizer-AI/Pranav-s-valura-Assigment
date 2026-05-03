"""Risk Assessment agent — WORK IN PROGRESS.

The second specialist agent. Speaks to the PROTECT half of the mission:
quantify the user's downside before it bites.

Status (this branch): module scaffold + types only. No real computations
yet. The intent is to mirror the Portfolio Health pattern — deterministic
math from holdings + market data, plain-language summary rendered locally,
optional LLM polish layer added later.

Planned scope before this branch ships:
  - max drawdown over the holding window (per-position and portfolio-level)
  - portfolio beta vs the user's benchmark
  - currency exposure breakdown (for users like usr_006)
  - simple stress-test bands ("if markets drop 30%, your portfolio drops X")

Out of scope for v1:
  - Monte Carlo VaR (overkill for novices, hard to explain)
  - factor decomposition (Fama-French style — not legible to a novice)
  - tail-risk hedging recommendations (that's the strategy agent's job)

This file deliberately raises NotImplementedError on the public surface
so any caller knows it isn't ready. The registry is left wired to the
generic stub for now; flipping it over to this module is the last commit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

from src.agents.disclaimer import REGULATORY_DISCLAIMER
from src.market_data import MarketDataProvider
from src.models import AgentResponse, Entities, UserContext


@dataclass(frozen=True)
class RiskMetrics:
    """The structured-output shape this agent will emit when complete."""

    max_drawdown_pct: float
    portfolio_beta: float
    benchmark: str
    currency_exposure: dict[str, float]   # ISO 4217 -> % of portfolio
    stress_scenarios: dict[str, float]    # scenario name -> projected loss %
    notes: list[str]


def run(
    user: UserContext | dict,
    *,
    provider: MarketDataProvider | None = None,
    intent: str = "risk_assessment",
    entities: Entities | None = None,
    llm: Any = None,  # noqa: ARG001 - reserved
) -> dict[str, Any]:
    """Compute the structured risk envelope. NOT YET IMPLEMENTED."""
    raise NotImplementedError("risk_assessment.run is in progress on this branch")


async def stream(
    user: UserContext | dict,
    *,
    intent: str = "risk_assessment",
    entities: Entities | None = None,
    provider: MarketDataProvider | None = None,
    llm: Any = None,
) -> AsyncIterator[dict[str, Any]]:
    """Streaming version of `run`. NOT YET IMPLEMENTED."""
    raise NotImplementedError("risk_assessment.stream is in progress on this branch")
    yield  # pragma: no cover - keeps Python happy about the async generator
