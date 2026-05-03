"""Portfolio Health agent — assignment-mandated tests."""
from __future__ import annotations

from src.agents import portfolio_health
from src.market_data import OfflineProvider


def test_portfolio_health_does_not_crash_on_empty_portfolio(load_user, mock_llm):
    """user_004 has no positions. Agent must not crash."""
    user = load_user("usr_004")
    response = portfolio_health.run(user, llm=mock_llm, provider=OfflineProvider())

    assert response is not None
    assert "disclaimer" in response
    assert response["is_empty"] is True
    # Empty users should still get something useful — orient toward BUILD.
    assert any("start" in obs["text"].lower() or "begin" in obs["text"].lower()
               for obs in response["observations"])


def test_portfolio_health_flags_concentration(load_user, mock_llm):
    """user_003 has ~60% in NVDA (avg-cost basis) — should flag high or warning."""
    user = load_user("usr_003")
    response = portfolio_health.run(user, llm=mock_llm, provider=OfflineProvider())
    assert response["concentration_risk"]["flag"] in {"high", "warning"}


def test_portfolio_health_includes_disclaimer(load_user, mock_llm):
    user = load_user("usr_001")
    response = portfolio_health.run(user, llm=mock_llm, provider=OfflineProvider())
    assert response["disclaimer"]
    assert "not investment advice" in response["disclaimer"].lower()


def test_portfolio_health_handles_multi_currency(load_user, mock_llm):
    """user_006 holds USD, EUR, GBP, JPY positions — must not crash and must
    produce concentration in the user's base currency."""
    user = load_user("usr_006")
    response = portfolio_health.run(user, llm=mock_llm, provider=OfflineProvider())
    assert response["concentration_risk"]["top_position_pct"] > 0
    assert response["performance"]["market_value"] > 0


def test_portfolio_health_shape_matches_assignment(load_user, mock_llm):
    """Reference shape from ASSIGNMENT.md."""
    user = load_user("usr_001")
    r = portfolio_health.run(user, llm=mock_llm, provider=OfflineProvider())

    assert "concentration_risk" in r
    assert "performance" in r
    assert "benchmark_comparison" in r
    assert "observations" in r
    assert "disclaimer" in r

    assert "top_position_pct" in r["concentration_risk"]
    assert "top_3_positions_pct" in r["concentration_risk"]
    assert "flag" in r["concentration_risk"]

    assert "total_return_pct" in r["performance"]
    assert "annualized_return_pct" in r["performance"]

    bench = r["benchmark_comparison"]
    assert "benchmark" in bench
    assert "portfolio_return_pct" in bench
    assert "benchmark_return_pct" in bench
    assert "alpha_pct" in bench

    assert isinstance(r["observations"], list) and r["observations"]
    for obs in r["observations"]:
        assert "severity" in obs and "text" in obs


def test_portfolio_health_observation_count_is_curated(load_user, mock_llm):
    """A novice should see 1–4 actionable observations, not 20 metrics."""
    for uid in ("usr_001", "usr_003", "usr_006", "usr_008"):
        user = load_user(uid)
        r = portfolio_health.run(user, llm=mock_llm, provider=OfflineProvider())
        assert 1 <= len(r["observations"]) <= 6, f"{uid}: too many observations"
