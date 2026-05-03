"""Entity matcher used by the gold-set tests.

Implements the rules in fixtures/README.md:
  - tickers: case-folded, exchange suffix optional (AAPL matches AAPL.US)
  - topics/sectors: case-folded substring-set match
  - amount/rate: ±5%
  - period_years: exact int
  - currency/index/horizon/time_period/action/goal/frequency: vocabulary token
"""
from __future__ import annotations

from typing import Any


def _normalize_ticker(t: str) -> str:
    return t.upper().split(".")[0]


def matches_entities(actual: dict[str, Any], expected: dict[str, Any]) -> tuple[bool, str | None]:
    """Subset-match `actual` against `expected`. Returns (ok, missing_field)."""
    if isinstance(actual, dict):
        get = actual.get
    else:
        def get(k):  # type: ignore[no-untyped-def]
            return getattr(actual, k, None)

    for field, exp_value in expected.items():
        act_value = get(field)
        if act_value is None:
            return False, field

        if field == "tickers":
            exp_set = {_normalize_ticker(t) for t in exp_value}
            act_set = {_normalize_ticker(t) for t in act_value}
            if not exp_set.issubset(act_set):
                return False, field
        elif field in ("topics", "sectors"):
            exp_set = {s.lower() for s in exp_value}
            act_set = {s.lower() for s in act_value}
            if not exp_set.issubset(act_set):
                return False, field
        elif field in ("amount", "rate"):
            try:
                if abs(float(act_value) - float(exp_value)) > abs(float(exp_value)) * 0.05:
                    return False, field
            except (TypeError, ValueError):
                return False, field
        elif field == "period_years":
            try:
                if int(act_value) != int(exp_value):
                    return False, field
            except (TypeError, ValueError):
                return False, field
        else:
            if str(act_value).lower() != str(exp_value).lower():
                return False, field
    return True, None
