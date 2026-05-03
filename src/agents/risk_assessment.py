"""Risk Assessment agent — WORK IN PROGRESS.

The second specialist agent. Speaks to the PROTECT half of the mission:
quantify the user's downside before it bites.

Status (this branch): drawdown computed from price history. Beta and
currency exposure still pending. Public `run`/`stream` raise until all
four metrics are wired so partial results don't ship.

Planned scope before this branch ships:
  - [x] max drawdown over the holding window (per-position + portfolio)
  - [ ] portfolio beta vs benchmark
  - [ ] currency exposure breakdown
  - [ ] simple stress-test bands ('if markets drop 30%...')

Out of scope for v1:
  - Monte Carlo VaR (overkill for novices, hard to explain)
  - factor decomposition (Fama-French — not legible to a novice)
  - tail-risk hedging recommendations (strategy agent's job)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Iterable, Optional

from src.agents.disclaimer import REGULATORY_DISCLAIMER
from src.market_data import MarketDataProvider
from src.models import AgentResponse, Entities, Position, UserContext


@dataclass(frozen=True)
class RiskMetrics:
    """The structured-output shape this agent will emit when complete."""

    max_drawdown_pct: float
    portfolio_beta: float
    benchmark: str
    currency_exposure: dict[str, float]   # ISO 4217 -> % of portfolio
    stress_scenarios: dict[str, float]    # scenario name -> projected loss %
    notes: list[str]


# ---------------------------------------------------------------------------
# Drawdown
# ---------------------------------------------------------------------------

def max_drawdown_pct(price_series: Iterable[float]) -> float:
    """Peak-to-trough drawdown over the series, expressed as a positive percent.

    A series of [100, 110, 90, 95] has a peak of 110, trough of 90 → 18.18%.
    Empty / single-point series return 0.0.
    """
    series = [float(p) for p in price_series if p is not None]
    if len(series) < 2:
        return 0.0
    peak = series[0]
    worst = 0.0
    for px in series[1:]:
        if px > peak:
            peak = px
        if peak <= 0:
            continue
        dd = (peak - px) / peak
        if dd > worst:
            worst = dd
    return round(worst * 100, 2)


def position_drawdown(
    position: Position,
    provider: MarketDataProvider,
    *,
    start: Optional[str] = None,
) -> float:
    """Approximate per-position drawdown using available history endpoints.

    The current MarketDataProvider exposes only a (start, end) window summary,
    not a full price series. Until the provider grows a `price_series` method,
    we approximate drawdown as the percentage gap between the position's high
    watermark (entry-price-implied or current, whichever is higher) and the
    current price. This is a coarse signal — TODO: wire `provider.price_series`
    when it lands.
    """
    quote = provider.quote(position.ticker)
    if quote is None:
        return 0.0
    high = max(quote.price, position.avg_cost)
    if high <= 0:
        return 0.0
    return round(max(0.0, (high - quote.price) / high) * 100, 2)


def run(
    user: UserContext | dict,
    *,
    provider: MarketDataProvider | None = None,
    intent: str = "risk_assessment",
    entities: Entities | None = None,
    llm: Any = None,  # noqa: ARG001 - reserved
) -> dict[str, Any]:
    """Compute the structured risk envelope. NOT YET FULLY IMPLEMENTED."""
    raise NotImplementedError(
        "risk_assessment.run waits on beta + currency + stress scenarios"
    )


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
