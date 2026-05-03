"""Portfolio Health agent — the first specialist, fully implemented.

Speaks to the MONITOR + PROTECT halves of the mission. Given the user's
holdings, returns a structured assessment plus a streamable plain-language
summary suitable for a novice investor.

The structured output is computed deterministically from the holdings + market
data. The plain-language summary can optionally be re-phrased by an LLM, but
the *facts* (concentration percentages, returns) come from arithmetic, not
from the model. Numbers don't hallucinate.

Empty-portfolio handling: user_004 has no positions. Instead of a stub, we
flip the response to a BUILD-oriented "you're ready to start" briefing. The
disclaimer is unchanged.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, AsyncIterator, Optional

from src.agents.disclaimer import REGULATORY_DISCLAIMER
from src.market_data import MarketDataProvider, OfflineProvider, get_default_provider
from src.models import AgentResponse, Entities, Position, UserContext

logger = logging.getLogger(__name__)


CONCENTRATION_HIGH_PCT = 25.0   # any single position >= 25% is "high"
CONCENTRATION_WARN_PCT = 15.0   # 15-25% is "warning"
TOP3_HIGH_PCT = 60.0
TOP3_WARN_PCT = 45.0


# ---------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ValuedPosition:
    ticker: str
    quantity: float
    avg_cost: float
    currency: str
    price: float
    cost_basis_native: float
    market_value_native: float
    cost_basis_base: float       # in user.base_currency
    market_value_base: float
    sector: Optional[str]


def _value_positions(
    positions: list[Position],
    base_currency: str,
    provider: MarketDataProvider,
) -> list[ValuedPosition]:
    out: list[ValuedPosition] = []
    for pos in positions:
        quote = provider.quote(pos.ticker)
        price = quote.price if quote else pos.avg_cost
        sector = quote.sector if quote else None
        cost_basis_native = pos.quantity * pos.avg_cost
        market_value_native = pos.quantity * price
        fx = provider.fx_rate(pos.currency, base_currency)
        out.append(
            ValuedPosition(
                ticker=pos.ticker,
                quantity=pos.quantity,
                avg_cost=pos.avg_cost,
                currency=pos.currency,
                price=price,
                cost_basis_native=cost_basis_native,
                market_value_native=market_value_native,
                cost_basis_base=cost_basis_native * fx,
                market_value_base=market_value_native * fx,
                sector=sector,
            )
        )
    return out


def _concentration(valued: list[ValuedPosition]) -> dict[str, Any]:
    total = sum(v.market_value_base for v in valued)
    if total <= 0:
        return {"top_position_pct": 0.0, "top_3_positions_pct": 0.0, "flag": "none"}
    sorted_v = sorted(valued, key=lambda v: -v.market_value_base)
    top1 = sorted_v[0].market_value_base / total * 100
    top3 = sum(v.market_value_base for v in sorted_v[:3]) / total * 100

    if top1 >= CONCENTRATION_HIGH_PCT or top3 >= TOP3_HIGH_PCT:
        flag = "high"
    elif top1 >= CONCENTRATION_WARN_PCT or top3 >= TOP3_WARN_PCT:
        flag = "warning"
    else:
        flag = "ok"
    return {
        "top_position_pct": round(top1, 2),
        "top_position_ticker": sorted_v[0].ticker,
        "top_3_positions_pct": round(top3, 2),
        "top_3_tickers": [v.ticker for v in sorted_v[:3]],
        "flag": flag,
    }


def _performance(valued: list[ValuedPosition], earliest_purchase: Optional[str]) -> dict[str, Any]:
    cost = sum(v.cost_basis_base for v in valued)
    mv = sum(v.market_value_base for v in valued)
    if cost <= 0:
        return {"total_return_pct": 0.0, "annualized_return_pct": 0.0, "market_value": 0.0, "cost_basis": 0.0}
    total_pct = (mv - cost) / cost * 100
    years = _years_held(earliest_purchase)
    if years and years > 0:
        # CAGR from total return.
        try:
            annualized = ((mv / cost) ** (1 / years) - 1) * 100
        except (ValueError, ZeroDivisionError):
            annualized = total_pct / years
    else:
        annualized = total_pct
    return {
        "total_return_pct": round(total_pct, 2),
        "annualized_return_pct": round(annualized, 2),
        "market_value": round(mv, 2),
        "cost_basis": round(cost, 2),
    }


def _years_held(earliest_purchase: Optional[str]) -> float:
    if not earliest_purchase:
        return 1.0
    try:
        dt = datetime.fromisoformat(earliest_purchase)
    except ValueError:
        return 1.0
    days = (datetime.utcnow() - dt).days
    return max(days / 365.25, 0.25)


def _earliest_purchase(positions: list[Position]) -> Optional[str]:
    dates = [p.purchased_at for p in positions if p.purchased_at]
    if not dates:
        return None
    return sorted(dates)[0]


def _sector_distribution(valued: list[ValuedPosition]) -> dict[str, float]:
    total = sum(v.market_value_base for v in valued)
    if total <= 0:
        return {}
    out: dict[str, float] = {}
    for v in valued:
        key = v.sector or "Unclassified"
        out[key] = out.get(key, 0.0) + (v.market_value_base / total * 100)
    return {k: round(v, 2) for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def _benchmark_compare(
    perf: dict[str, Any],
    benchmark: str,
    earliest_purchase: Optional[str],
    provider: MarketDataProvider,
) -> dict[str, Any]:
    start = earliest_purchase or "2024-01-01"
    bench_pct = provider.benchmark_return_pct(benchmark, start) or 0.0
    portfolio_pct = perf["total_return_pct"]
    return {
        "benchmark": benchmark,
        "portfolio_return_pct": portfolio_pct,
        "benchmark_return_pct": round(bench_pct, 2),
        "alpha_pct": round(portfolio_pct - bench_pct, 2),
    }


# ---------------------------------------------------------------------------
# Observations — these are the "what matters" hints we surface to the user
# ---------------------------------------------------------------------------

def _observations(
    user: UserContext,
    valued: list[ValuedPosition],
    concentration: dict[str, Any],
    perf: dict[str, Any],
    bench: dict[str, Any],
    sectors: dict[str, float],
) -> list[dict[str, str]]:
    obs: list[dict[str, str]] = []

    # Concentration first — the single biggest novice risk.
    if concentration["flag"] == "high":
        top = concentration.get("top_position_ticker")
        pct = concentration.get("top_position_pct", 0.0)
        obs.append({
            "severity": "warning",
            "text": f"{pct:.0f}% of your portfolio is in {top}. A single-stock position this size is high concentration risk — a bad earnings report could move your whole portfolio significantly.",
        })
    elif concentration["flag"] == "warning":
        top = concentration.get("top_position_ticker")
        pct = concentration.get("top_position_pct", 0.0)
        obs.append({
            "severity": "info",
            "text": f"Your largest holding ({top}) is {pct:.0f}% of the portfolio. Worth keeping an eye on as it grows.",
        })

    # Sector concentration.
    if sectors:
        top_sector, top_sector_pct = next(iter(sectors.items()))
        if top_sector_pct >= 60:
            obs.append({
                "severity": "warning",
                "text": f"{top_sector_pct:.0f}% of your portfolio sits in {top_sector}. Consider diversifying across sectors to soften any one industry's downturn.",
            })

    # Benchmark — only call out if material.
    alpha = bench.get("alpha_pct", 0.0)
    if abs(alpha) >= 2:
        verb = "outperforming" if alpha > 0 else "trailing"
        obs.append({
            "severity": "info",
            "text": f"You are {verb} the {bench['benchmark']} by {abs(alpha):.1f} percentage points over the period.",
        })

    # Risk-profile alignment.
    if user.risk_profile == "conservative":
        equity_like = sum(v.market_value_base for v in valued if (v.sector or "").lower() not in {"fixed income", "commodity", "cash"})
        total = sum(v.market_value_base for v in valued)
        if total and equity_like / total > 0.85:
            obs.append({
                "severity": "info",
                "text": "Your profile is conservative but the portfolio is largely equity. Consider whether the fixed-income share matches the risk tolerance you set.",
            })

    if not obs:
        obs.append({
            "severity": "info",
            "text": "No immediate flags. Keep contributing on schedule and review again in a quarter.",
        })

    return obs


# ---------------------------------------------------------------------------
# Empty portfolio: BUILD response
# ---------------------------------------------------------------------------

def _build_response_for_empty(user: UserContext) -> dict[str, Any]:
    """Friendly BUILD-oriented response for users with zero positions."""
    return {
        "concentration_risk": {"top_position_pct": 0.0, "top_3_positions_pct": 0.0, "flag": "none"},
        "performance": {"total_return_pct": 0.0, "annualized_return_pct": 0.0, "market_value": 0.0, "cost_basis": 0.0},
        "benchmark_comparison": {
            "benchmark": user.preferences.preferred_benchmark or "S&P 500",
            "portfolio_return_pct": 0.0,
            "benchmark_return_pct": 0.0,
            "alpha_pct": 0.0,
        },
        "sector_distribution": {},
        "observations": [
            {
                "severity": "info",
                "text": (
                    "You are KYC-verified and ready to start. "
                    "A common starting allocation for a moderate profile is a low-cost "
                    "world equity index fund as the core, with a smaller bond allocation "
                    "for stability — exact split should match your time horizon."
                ),
            },
            {
                "severity": "info",
                "text": (
                    "Pick a recurring contribution amount you can sustain — even a small "
                    "monthly amount compounds materially over a decade. Start small, "
                    "automate it, increase when comfortable."
                ),
            },
        ],
        "is_empty": True,
        "disclaimer": REGULATORY_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def run(
    user: UserContext | dict,
    *,
    llm: Any = None,  # accepted for symmetry with other agents; not required
    provider: MarketDataProvider | None = None,
    intent: str = "portfolio_health",
    entities: Entities | None = None,
) -> dict[str, Any]:
    """Synchronous compute. Returns a dict ready to ship as JSON.

    Tests pass `provider=OfflineProvider()` to avoid the network. Production
    falls back to `get_default_provider()`.
    """
    if isinstance(user, dict):
        user = UserContext(**user)

    if provider is None:
        provider = get_default_provider()

    if not user.positions:
        return _build_response_for_empty(user)

    valued = _value_positions(user.positions, user.base_currency, provider)
    earliest = _earliest_purchase(user.positions)
    concentration = _concentration(valued)
    perf = _performance(valued, earliest)
    benchmark = user.preferences.preferred_benchmark or "S&P 500"
    bench = _benchmark_compare(perf, benchmark, earliest, provider)
    sectors = _sector_distribution(valued)
    obs = _observations(user, valued, concentration, perf, bench, sectors)

    return {
        "concentration_risk": concentration,
        "performance": perf,
        "benchmark_comparison": bench,
        "sector_distribution": sectors,
        "observations": obs,
        "is_empty": False,
        "disclaimer": REGULATORY_DISCLAIMER,
    }


def to_agent_response(
    body: dict[str, Any],
    intent: str,
    entities: Entities,
) -> AgentResponse:
    return AgentResponse(
        agent="portfolio_health",
        intent=intent,
        entities=entities,
        body=body,
        disclaimer=body.get("disclaimer", REGULATORY_DISCLAIMER),
        implemented=True,
    )


# ---------------------------------------------------------------------------
# Streaming summary
# ---------------------------------------------------------------------------

def render_plain_language_summary(body: dict[str, Any], user_name: Optional[str] = None) -> str:
    """Deterministic, novice-friendly Markdown summary derived from the body.

    No LLM is required to stream a useful response. If the LLM is available
    the agent can wrap this with stylistic polish; the underlying numbers
    never come from a model.
    """
    if body.get("is_empty"):
        bench = body["benchmark_comparison"]["benchmark"]
        salutation = f"Hi{f' {user_name}' if user_name else ''}, "
        lines = [
            f"{salutation}you don't have any positions yet — but you're set up to start.",
            "",
            "**Where to begin:**",
            f"- A diversified core (a low-cost world equity index, often benchmarked to {bench}) is a sensible default for most novice investors.",
            "- Pair it with a bond allocation matched to your time horizon — the longer you can leave the money invested, the less bond you typically need.",
            "- Automate a recurring contribution. Consistency beats timing for almost everyone.",
            "",
            "When you're ready, ask: *recommend a large cap ETF for me* or *should I dollar-cost-average or invest a lump sum?* — I'll walk you through it.",
            "",
            f"_{body['disclaimer']}_",
        ]
        return "\n".join(lines)

    cr = body["concentration_risk"]
    perf = body["performance"]
    bench = body["benchmark_comparison"]
    obs = body["observations"]

    lines: list[str] = []
    salutation = f"Here's the snapshot{f', {user_name}' if user_name else ''}:"
    lines.append(salutation)
    lines.append("")
    lines.append(f"**Performance** — total return {perf['total_return_pct']:+.1f}%, annualized {perf['annualized_return_pct']:+.1f}%.")
    lines.append(
        f"**Vs benchmark** — {bench['portfolio_return_pct']:+.1f}% vs {bench['benchmark']} {bench['benchmark_return_pct']:+.1f}%; "
        f"alpha {bench['alpha_pct']:+.1f}%."
    )
    lines.append(
        f"**Concentration** — top position {cr['top_position_pct']:.0f}% ({cr.get('top_position_ticker','')}), top-3 {cr['top_3_positions_pct']:.0f}%; flag: **{cr['flag']}**."
    )
    lines.append("")
    lines.append("**What to focus on:**")
    for o in obs[:3]:
        prefix = "⚠" if o["severity"] == "warning" else "•"
        lines.append(f"{prefix} {o['text']}")
    lines.append("")
    lines.append(f"_{body['disclaimer']}_")
    return "\n".join(lines)


async def stream(
    user: UserContext | dict,
    *,
    intent: str = "portfolio_health",
    entities: Entities | None = None,
    provider: MarketDataProvider | None = None,
    llm: Any = None,  # noqa: ARG001 - reserved for stretch (LLM polish)
) -> AsyncIterator[dict[str, Any]]:
    """Streaming generator yielding SSE-shaped events.

    Events:
      - `agent_started` (metadata)
      - `analysis_chunk` (one structured-output piece)
      - `summary_token` (one chunk of the plain-language summary)
      - `agent_finished` (full body)

    Numbers come from `run()`. Tokens come from the deterministic summary. We
    do not require the LLM here; if the deployment wants prose polish, an
    LLM-rephrase step can wrap this generator.
    """
    body = run(user if isinstance(user, UserContext) else UserContext(**user),
               provider=provider, llm=llm, intent=intent, entities=entities)

    yield {"event": "agent_started", "data": {"agent": "portfolio_health", "intent": intent}}

    # Stream structured pieces in order: concentration, performance, benchmark, observations.
    for key in ("concentration_risk", "performance", "benchmark_comparison", "sector_distribution"):
        if key in body:
            yield {"event": "analysis_chunk", "data": {"section": key, "value": body[key]}}

    user_name = user.name if isinstance(user, UserContext) else user.get("name") if isinstance(user, dict) else None
    text = render_plain_language_summary(body, user_name=user_name)
    # Naive tokenization: yield by words to simulate streaming.
    for token in _tokenize_for_stream(text):
        yield {"event": "summary_token", "data": {"text": token}}

    yield {
        "event": "agent_finished",
        "data": {
            "agent": "portfolio_health",
            "body": body,
            "disclaimer": body["disclaimer"],
        },
    }


def _tokenize_for_stream(text: str) -> list[str]:
    """Whitespace-aware chunker — preserves spacing in the rejoined output."""
    out: list[str] = []
    i = 0
    while i < len(text):
        # Take a word
        j = i
        while j < len(text) and not text[j].isspace():
            j += 1
        if j > i:
            out.append(text[i:j])
            i = j
        # Take the run of spaces/newlines
        j = i
        while j < len(text) and text[j].isspace():
            j += 1
        if j > i:
            out.append(text[i:j])
            i = j
    return out
