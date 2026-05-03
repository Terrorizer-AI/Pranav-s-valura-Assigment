"""Market data abstraction.

Two implementations:

* `YFinanceProvider` — wraps the `yfinance` library. Used in production. Cheap,
  free, no API key. A real platform would route this through a paid feed.
* `OfflineProvider` — deterministic, seedable mock. Used in tests so they can
  run without a network connection. Returns reasonable synthetic numbers based
  on a per-ticker seed so the same ticker yields the same price every run.

The Portfolio Health agent depends on `MarketDataProvider` (the protocol),
not on any concrete class. Tests inject `OfflineProvider`. CI never hits the
network.

Caching: in-process LRU with a configurable TTL. We never hot-loop on yahoo.
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import dataclass
from typing import Optional, Protocol

from src.config import get_settings


@dataclass(frozen=True)
class Quote:
    """One snapshot quote."""

    ticker: str
    price: float
    currency: str
    sector: Optional[str] = None
    name: Optional[str] = None


@dataclass(frozen=True)
class HistoryWindow:
    """A simple total-return summary over a window."""

    ticker: str
    start_price: float
    end_price: float
    start_date: str
    end_date: str

    @property
    def total_return_pct(self) -> float:
        if not self.start_price:
            return 0.0
        return round((self.end_price - self.start_price) / self.start_price * 100, 2)


class MarketDataProvider(Protocol):
    def quote(self, ticker: str) -> Optional[Quote]: ...

    def fx_rate(self, src: str, dst: str) -> float: ...

    def history(self, ticker: str, start: str, end: str | None = None) -> Optional[HistoryWindow]: ...

    def benchmark_return_pct(self, benchmark: str, start: str, end: str | None = None) -> Optional[float]: ...


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class _TTLCache:
    """Tiny TTL cache. Per-process, thread-safe."""

    def __init__(self, ttl_s: int) -> None:
        self._ttl_s = ttl_s
        self._data: dict[str, tuple[float, object]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> object | None:
        with self._lock:
            entry = self._data.get(key)
            if not entry:
                return None
            exp, val = entry
            if exp < time.time():
                self._data.pop(key, None)
                return None
            return val

    def set(self, key: str, value: object) -> None:
        with self._lock:
            self._data[key] = (time.time() + self._ttl_s, value)


# ---------------------------------------------------------------------------
# Offline / mock provider — seeded by ticker hash
# ---------------------------------------------------------------------------

# Coarse FX rates around 2025; only used when yfinance is unavailable.
# These are acceptable defaults — the real number resolves via yfinance.
_OFFLINE_FX_USD = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "JPY": 0.0066,
    "SGD": 0.74,
    "HKD": 0.128,
    "CAD": 0.74,
    "AUD": 0.66,
    "CHF": 1.13,
    "CNY": 0.14,
    "INR": 0.012,
}

# Reasonable currency-of-listing for common tickers.
_OFFLINE_CCY = {
    "AAPL": "USD", "MSFT": "USD", "NVDA": "USD", "GOOGL": "USD", "META": "USD",
    "AMZN": "USD", "TSLA": "USD", "AMD": "USD", "QQQ": "USD", "VTI": "USD",
    "VXUS": "USD", "BND": "USD", "VOO": "USD", "JNJ": "USD", "PG": "USD",
    "KO": "USD", "VYM": "USD", "SCHD": "USD", "TLT": "USD", "GOLD": "USD",
    "BTC-USD": "USD", "ETH-USD": "USD", "SPY": "USD", "TSM": "USD", "BABA": "USD",
    "HSBA.L": "GBP", "BARC.L": "GBP", "LLOY.L": "GBP",
    "ASML.AS": "EUR", "SAP.DE": "EUR",
    "7203.T": "JPY", "6758.T": "JPY",
    "0700.HK": "HKD",
    "005930.KS": "KRW",
}

# Sector hints for sample tickers.
_OFFLINE_SECTOR = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Technology", "META": "Technology", "AMZN": "Consumer Discretionary",
    "TSLA": "Consumer Discretionary", "AMD": "Technology", "QQQ": "Index Fund",
    "VTI": "Index Fund", "VXUS": "Index Fund", "BND": "Fixed Income",
    "VOO": "Index Fund", "JNJ": "Healthcare", "PG": "Consumer Staples",
    "KO": "Consumer Staples", "VYM": "Dividend ETF", "SCHD": "Dividend ETF",
    "TLT": "Fixed Income", "GOLD": "Commodity", "ASML.AS": "Technology",
    "HSBA.L": "Financials", "BARC.L": "Financials", "7203.T": "Consumer Discretionary",
    "SPY": "Index Fund",
}


def _seed(ticker: str) -> int:
    return int(hashlib.md5(ticker.encode("utf-8")).hexdigest(), 16)


class OfflineProvider:
    """Deterministic mock provider. Same ticker, same numbers, every run."""

    def __init__(self) -> None:
        self._cache = _TTLCache(ttl_s=get_settings().market_data_ttl_s)

    def quote(self, ticker: str) -> Optional[Quote]:
        if not ticker:
            return None
        cached = self._cache.get(f"q:{ticker}")
        if cached is not None:
            return cached  # type: ignore[return-value]

        s = _seed(ticker.upper())
        # Synthetic but plausible price in [10, 500].
        price = round(10 + (s % 49000) / 100, 2)
        currency = _OFFLINE_CCY.get(ticker.upper(), _OFFLINE_CCY.get(ticker.split(".")[0].upper(), "USD"))
        sector = _OFFLINE_SECTOR.get(ticker.upper(), _OFFLINE_SECTOR.get(ticker.split(".")[0].upper()))
        q = Quote(ticker=ticker.upper(), price=price, currency=currency, sector=sector, name=None)
        self._cache.set(f"q:{ticker}", q)
        return q

    def fx_rate(self, src: str, dst: str) -> float:
        src = src.upper()
        dst = dst.upper()
        if src == dst:
            return 1.0
        src_to_usd = _OFFLINE_FX_USD.get(src, 1.0)
        dst_to_usd = _OFFLINE_FX_USD.get(dst, 1.0)
        if dst_to_usd == 0:
            return 1.0
        return round(src_to_usd / dst_to_usd, 6)

    def history(self, ticker: str, start: str, end: str | None = None) -> Optional[HistoryWindow]:
        q = self.quote(ticker)
        if q is None:
            return None
        # Synthetic CAGR derived from the same seed; bounded for reasonableness.
        s = _seed(ticker.upper())
        cagr = ((s % 35) - 5) / 100  # -5% .. +30%
        # Pretend the position has been held ~1 year for offline mode.
        start_price = round(q.price / (1 + cagr), 2) if (1 + cagr) > 0 else q.price * 0.9
        return HistoryWindow(
            ticker=ticker.upper(),
            start_price=max(start_price, 0.01),
            end_price=q.price,
            start_date=start,
            end_date=end or start,
        )

    def benchmark_return_pct(self, benchmark: str, start: str, end: str | None = None) -> Optional[float]:
        # Stable per-benchmark synthetic. Around historical equity averages.
        defaults = {
            "S&P 500": 12.0,
            "FTSE 100": 7.5,
            "NIKKEI 225": 9.0,
            "MSCI World": 10.5,
            "QQQ": 15.0,
            "NASDAQ": 14.5,
            "Dow Jones": 9.5,
        }
        return defaults.get(benchmark, 10.0)


# ---------------------------------------------------------------------------
# yfinance provider
# ---------------------------------------------------------------------------

class YFinanceProvider:
    """yfinance-backed provider.

    Imports yfinance lazily so test environments without it don't pay the
    import cost. If yfinance is missing or a call fails, methods return None
    and callers fall back to the offline provider.
    """

    def __init__(self) -> None:
        self._cache = _TTLCache(ttl_s=get_settings().market_data_ttl_s)
        self._fallback = OfflineProvider()

    def _yf(self):  # pragma: no cover - thin import
        import yfinance as yf  # type: ignore
        return yf

    def quote(self, ticker: str) -> Optional[Quote]:
        if not ticker:
            return None
        cached = self._cache.get(f"q:{ticker}")
        if cached is not None:
            return cached  # type: ignore[return-value]
        try:
            yf = self._yf()
            t = yf.Ticker(ticker)
            info = getattr(t, "fast_info", None)
            price = float(info["last_price"]) if info and "last_price" in info else None
            if price is None or math.isnan(price):
                return self._fallback.quote(ticker)
            currency = (info.get("currency") if info else None) or _OFFLINE_CCY.get(ticker.upper(), "USD")
            q = Quote(ticker=ticker.upper(), price=price, currency=currency, sector=None, name=None)
            self._cache.set(f"q:{ticker}", q)
            return q
        except Exception:
            return self._fallback.quote(ticker)

    def fx_rate(self, src: str, dst: str) -> float:
        if src.upper() == dst.upper():
            return 1.0
        cache_key = f"fx:{src}:{dst}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return float(cached)  # type: ignore[arg-type]
        try:
            yf = self._yf()
            symbol = f"{src.upper()}{dst.upper()}=X"
            t = yf.Ticker(symbol)
            info = getattr(t, "fast_info", None)
            rate = float(info["last_price"]) if info and "last_price" in info else None
            if rate is None or math.isnan(rate):
                return self._fallback.fx_rate(src, dst)
            self._cache.set(cache_key, rate)
            return rate
        except Exception:
            return self._fallback.fx_rate(src, dst)

    def history(self, ticker: str, start: str, end: str | None = None) -> Optional[HistoryWindow]:
        cache_key = f"h:{ticker}:{start}:{end or ''}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached  # type: ignore[return-value]
        try:
            yf = self._yf()
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if df is None or df.empty:
                return self._fallback.history(ticker, start, end)
            start_price = float(df.iloc[0]["Close"])
            end_price = float(df.iloc[-1]["Close"])
            window = HistoryWindow(
                ticker=ticker.upper(),
                start_price=start_price,
                end_price=end_price,
                start_date=str(df.index[0].date()),
                end_date=str(df.index[-1].date()),
            )
            self._cache.set(cache_key, window)
            return window
        except Exception:
            return self._fallback.history(ticker, start, end)

    def benchmark_return_pct(self, benchmark: str, start: str, end: str | None = None) -> Optional[float]:
        symbol_map = {
            "S&P 500": "^GSPC",
            "FTSE 100": "^FTSE",
            "NIKKEI 225": "^N225",
            "MSCI World": "URTH",
            "QQQ": "QQQ",
            "Dow Jones": "^DJI",
            "NASDAQ": "^IXIC",
        }
        sym = symbol_map.get(benchmark)
        if not sym:
            return self._fallback.benchmark_return_pct(benchmark, start, end)
        h = self.history(sym, start, end)
        if h is None:
            return self._fallback.benchmark_return_pct(benchmark, start, end)
        return h.total_return_pct


# ---------------------------------------------------------------------------
# Default selection
# ---------------------------------------------------------------------------

_default: MarketDataProvider | None = None


def get_default_provider(force_offline: bool = False) -> MarketDataProvider:
    """Return the provider used by the running app.

    `force_offline=True` is used by tests. In production we try yfinance and
    fall through to offline on import or runtime errors per-call.
    """
    global _default
    if _default is None or force_offline:
        if force_offline:
            return OfflineProvider()
        try:
            import yfinance  # noqa: F401
            _default = YFinanceProvider()
        except Exception:
            _default = OfflineProvider()
    return _default
