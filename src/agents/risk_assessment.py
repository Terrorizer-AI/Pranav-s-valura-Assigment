"""Risk Assessment agent — WORK IN PROGRESS.

The second specialist agent. Speaks to the PROTECT half of the mission:
quantify the user's downside before it bites.

Status (this branch): drawdown, currency exposure, and a placeholder
portfolio beta are wired. Stress scenarios still pending. Public
`run`/`stream` raise until everything is in so partial results don't ship.

Planned scope before this branch ships:
  - [x] max drawdown over the holding window (per-position + portfolio)
  - [x] portfolio beta vs benchmark (placeholder — needs return covariance)
  - [x] currency exposure breakdown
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


# ---------------------------------------------------------------------------
# Currency exposure
# ---------------------------------------------------------------------------

def currency_exposure(
    positions: list[Position],
    *,
    base_currency: str,
    provider: MarketDataProvider,
) -> dict[str, float]:
    """Percent of portfolio market-value held in each currency-of-listing.

    Returns native currencies, not the user's reporting currency. A SG-based
    user with USD/EUR/GBP/JPY positions sees the actual mix, which is what
    surfaces FX risk.
    """
    if not positions:
        return {}
    by_ccy: dict[str, float] = {}
    total_base = 0.0
    for pos in positions:
        quote = provider.quote(pos.ticker)
        price = quote.price if quote else pos.avg_cost
        mv_native = pos.quantity * price
        fx = provider.fx_rate(pos.currency, base_currency)
        mv_base = mv_native * fx
        total_base += mv_base
        by_ccy[pos.currency] = by_ccy.get(pos.currency, 0.0) + mv_base
    if total_base <= 0:
        return {}
    return {ccy: round(v / total_base * 100, 2) for ccy, v in sorted(by_ccy.items(), key=lambda kv: -kv[1])}


# ---------------------------------------------------------------------------
# Portfolio beta — placeholder
# ---------------------------------------------------------------------------

def portfolio_beta_placeholder(positions: list[Position]) -> float:
    """Placeholder beta. Returns 1.0 for an all-equity portfolio, scales down
    by the share of bond/fixed-income tickers.

    Real beta requires a covariance with the benchmark over a return series,
    which the current MarketDataProvider surface doesn't expose. This is the
    interim signal; replace with covariance-based beta when price_series lands.
    """
    if not positions:
        return 0.0
    bond_tickers = {"BND", "TLT", "AGG", "VGIT", "VCIT"}
    bond_share = sum(1 for p in positions if p.ticker.upper() in bond_tickers) / len(positions)
    return round(1.0 - 0.5 * bond_share, 2)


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
        "risk_assessment.run waits on stress scenarios + LLM polish wiring"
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
