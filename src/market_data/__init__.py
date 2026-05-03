"""Market data adapter — abstract provider, with yfinance + offline fallback."""
from src.market_data.provider import (
    Quote,
    HistoryWindow,
    MarketDataProvider,
    YFinanceProvider,
    OfflineProvider,
    get_default_provider,
)

__all__ = [
    "Quote",
    "HistoryWindow",
    "MarketDataProvider",
    "YFinanceProvider",
    "OfflineProvider",
    "get_default_provider",
]
