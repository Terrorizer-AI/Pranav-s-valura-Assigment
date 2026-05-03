"""Starter tests for the in-progress Risk Assessment agent.

Only covers the implemented surface (drawdown math, currency exposure,
placeholder beta). The public run/stream still raise; we assert that
explicitly so the WIP state is enforced rather than silently broken.

When the agent is feature-complete, the @pytest.mark.skip on the
end-to-end test below comes off and this file becomes the canonical
test suite for the agent.
"""
from __future__ import annotations

import pytest

from src.agents import risk_assessment
from src.market_data import OfflineProvider
from src.models import Position


def test_max_drawdown_pct_basic():
    # 100 → 110 → 90 → 95: peak 110, trough 90, dd = (110-90)/110 = 18.18%
    assert risk_assessment.max_drawdown_pct([100, 110, 90, 95]) == 18.18


def test_max_drawdown_pct_monotonically_increasing():
    assert risk_assessment.max_drawdown_pct([100, 105, 110, 120]) == 0.0


def test_max_drawdown_pct_empty_or_singleton():
    assert risk_assessment.max_drawdown_pct([]) == 0.0
    assert risk_assessment.max_drawdown_pct([100.0]) == 0.0


def test_max_drawdown_pct_drop_then_recover():
    # 100 → 50 → 100: drop is 50%, recovery doesn't undo the worst dd
    assert risk_assessment.max_drawdown_pct([100, 50, 100]) == 50.0


def test_currency_exposure_multi_currency(load_user):
    user = load_user("usr_006")
    positions = [Position(**p) for p in user["positions"]]
    expo = risk_assessment.currency_exposure(
        positions, base_currency=user["base_currency"], provider=OfflineProvider(),
    )
    # Multi-currency user — should show >1 currency.
    assert len(expo) >= 2
    assert sum(expo.values()) == pytest.approx(100.0, abs=0.5)


def test_currency_exposure_empty_portfolio():
    expo = risk_assessment.currency_exposure([], base_currency="USD", provider=OfflineProvider())
    assert expo == {}


def test_portfolio_beta_placeholder_all_equity(load_user):
    user = load_user("usr_001")
    positions = [Position(**p) for p in user["positions"]]
    beta = risk_assessment.portfolio_beta_placeholder(positions)
    assert beta == 1.0


def test_portfolio_beta_placeholder_with_bonds(load_user):
    """user_008 holds BND and TLT — bond-tickers should pull beta below 1.0."""
    user = load_user("usr_008")
    positions = [Position(**p) for p in user["positions"]]
    beta = risk_assessment.portfolio_beta_placeholder(positions)
    assert beta < 1.0


def test_run_raises_until_complete(load_user):
    """Sentinel: run() must raise NotImplementedError until the agent ships."""
    with pytest.raises(NotImplementedError):
        risk_assessment.run(load_user("usr_001"), provider=OfflineProvider())


@pytest.mark.skip(reason="WIP — pending stress_scenarios + LLM polish")
def test_risk_assessment_end_to_end(load_user):
    """Will assert the full structured envelope once run() is wired."""
    response = risk_assessment.run(load_user("usr_001"), provider=OfflineProvider())
    assert "max_drawdown_pct" in response
    assert "portfolio_beta" in response
    assert "currency_exposure" in response
    assert "stress_scenarios" in response
