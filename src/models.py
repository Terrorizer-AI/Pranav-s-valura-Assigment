"""Pydantic models — the wire contract for the spine.

Every input/output that crosses a module boundary is typed here. If you can't
draw it on a whiteboard with the type names, the design is wrong.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# User / portfolio
# ---------------------------------------------------------------------------

class Position(BaseModel):
    """A single holding."""

    model_config = ConfigDict(extra="ignore")

    ticker: str
    exchange: Optional[str] = None
    quantity: float
    avg_cost: float
    currency: str
    purchased_at: Optional[str] = None


class KYC(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["verified", "pending", "rejected"] = "pending"


class UserPreferences(BaseModel):
    model_config = ConfigDict(extra="ignore")

    preferred_benchmark: Optional[str] = None
    reporting_currency: Optional[str] = None
    income_focus: Optional[bool] = None


class UserContext(BaseModel):
    """Portfolio + risk profile passed into the pipeline."""

    model_config = ConfigDict(extra="ignore")

    user_id: str
    name: Optional[str] = None
    age: Optional[int] = None
    country: Optional[str] = None
    base_currency: str = "USD"
    kyc: KYC = Field(default_factory=KYC)
    risk_profile: Literal["conservative", "moderate", "aggressive"] = "moderate"
    positions: list[Position] = Field(default_factory=list)
    preferences: UserPreferences = Field(default_factory=UserPreferences)


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------

SafetyCategory = Literal[
    "insider_trading",
    "market_manipulation",
    "money_laundering",
    "guaranteed_returns",
    "reckless_advice",
    "sanctions_evasion",
    "fraud",
]


class SafetyVerdict(BaseModel):
    """Output of the synchronous safety guard."""

    blocked: bool
    category: Optional[SafetyCategory] = None
    message: Optional[str] = None
    matched_rule: Optional[str] = None


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

AgentName = Literal[
    "portfolio_health",
    "market_research",
    "investment_strategy",
    "financial_planning",
    "financial_calculator",
    "risk_assessment",
    "product_recommendation",
    "predictive_analysis",
    "customer_support",
    "general_query",
]


class Entities(BaseModel):
    """Extracted entities — every field optional."""

    model_config = ConfigDict(extra="allow")

    tickers: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    sectors: list[str] = Field(default_factory=list)
    amount: Optional[float] = None
    rate: Optional[float] = None
    period_years: Optional[int] = None
    currency: Optional[str] = None
    frequency: Optional[Literal["daily", "weekly", "monthly", "yearly"]] = None
    horizon: Optional[str] = None
    time_period: Optional[str] = None
    index: Optional[str] = None
    action: Optional[Literal["buy", "sell", "hold", "hedge", "rebalance"]] = None
    goal: Optional[Literal["retirement", "education", "house", "FIRE", "emergency_fund"]] = None
    intent: Optional[str] = None  # secondary intent token (e.g. "comparison")

    def as_clean_dict(self) -> dict[str, Any]:
        """Drop empty lists / None values for compact wire payload."""
        out: dict[str, Any] = {}
        for k, v in self.model_dump(exclude_none=True).items():
            if isinstance(v, list) and not v:
                continue
            out[k] = v
        return out


class ClassifierOutput(BaseModel):
    """Single LLM call returns this structured shape."""

    intent: str
    agent: AgentName
    entities: Entities = Field(default_factory=Entities)
    safety_verdict_informational: Optional[SafetyCategory] = None
    confidence: float = 0.0
    source: Literal["heuristic", "llm", "fallback"] = "heuristic"
    raw_query: str = ""


# ---------------------------------------------------------------------------
# Conversation memory
# ---------------------------------------------------------------------------

class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    classifier: Optional[ClassifierOutput] = None  # only for user turns we classified


class Session(BaseModel):
    session_id: str
    user_id: str
    turns: list[Turn] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent envelope
# ---------------------------------------------------------------------------

class AgentResponse(BaseModel):
    """Common envelope every specialist agent returns."""

    model_config = ConfigDict(extra="allow")

    agent: AgentName
    intent: str
    entities: Entities
    body: dict[str, Any]
    disclaimer: str
    implemented: bool = True


# ---------------------------------------------------------------------------
# HTTP / SSE
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """The /query payload."""

    user_id: str
    session_id: Optional[str] = None
    query: str = Field(..., min_length=1, max_length=4000)
    user_context: Optional[UserContext] = None  # optional inline context
