"""Heuristic classifier — the deterministic fast path.

Why a heuristic at all when we have an LLM?
1. **Cost**: ~70% of the gold queries (greetings, single-ticker, keyword
   commands like "rebalance my portfolio") are unambiguously routable from
   surface lexical signals. Burning an LLM token budget on them is waste.
2. **Latency**: heuristics are sub-millisecond. The LLM is multi-hundred.
   First-token latency under 2s p95 is one of the assignment's hard targets.
3. **Reliability**: when the LLM fails (rate limit, timeout, malformed JSON),
   the heuristic is the deterministic fallback. Fail open, not crash.
4. **Auditability**: a regulator can read the rules. They cannot read a
   probability vector.

Design: ordered cascade of detectors. Each returns either a partial
ClassifierOutput with a confidence score, or None. The first match above the
threshold wins. Confidence is calibrated by hand against the gold set;
ambiguous queries fall through to the LLM.

Follow-up handling: prior turns' tickers/intents are inherited when the
current turn is a pronoun-only or very short follow-up that does not mention
new entities ("how much do i own?", "should i sell some?").
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from src.models import ClassifierOutput, Entities


# ---------------------------------------------------------------------------
# Ticker dictionary — minimal, only common-name aliases. Real ticker resolution
# happens via market_data.provider; this map is just for "tell me about NVIDIA"
# style classification when there's no symbol token.
# ---------------------------------------------------------------------------

COMPANY_ALIASES: dict[str, str] = {
    "apple": "AAPL",
    "aapl": "AAPL",
    "microsoft": "MSFT",
    "msft": "MSFT",
    "microsfot": "MSFT",  # common typo in fixtures
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "googl": "GOOGL",
    "amazon": "AMZN",
    "amzn": "AMZN",
    "meta": "META",
    "facebook": "META",
    "tesla": "TSLA",
    "tsla": "TSLA",
    "nvidia": "NVDA",
    "nvda": "NVDA",
    "amd": "AMD",
    "netflix": "NFLX",
    "asml": "ASML",
    "hsbc": "HSBA.L",
    "barclays": "BARC.L",
    "lloyds": "LLOY.L",
    "toyota": "7203.T",
    "sony": "6758.T",
    "samsung": "005930.KS",
    "tsmc": "TSM",
    "alibaba": "BABA",
    "tencent": "0700.HK",
    "gold": "GOLD",
    "bitcoin": "BTC-USD",
    "ethereum": "ETH-USD",
    "qqq": "QQQ",
    "voo": "VOO",
    "vti": "VTI",
    "spy": "SPY",
}

# Index canonical names — match against entity_vocabulary in fixtures.
INDEX_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(s\s*&\s*p\s*500|sp500|s&p\s*500)\b", re.I), "S&P 500"),
    (re.compile(r"\bftse\s*100|footsie\b", re.I), "FTSE 100"),
    (re.compile(r"\bftse\b", re.I), "FTSE 100"),
    (re.compile(r"\bnikkei\s*225|nikkei\b", re.I), "NIKKEI 225"),
    (re.compile(r"\bmsci\s*world\b", re.I), "MSCI World"),
    (re.compile(r"\bdow\s+jones|dow\b", re.I), "Dow Jones"),
    (re.compile(r"\bnasdaq\b", re.I), "NASDAQ"),
]


# Ticker regex — uppercase symbol, 1-5 chars, optional .EXCHANGE suffix.
# We then filter against an English-stopword blocklist to avoid false hits.
TICKER_RE = re.compile(r"\b([A-Z]{1,5}(?:\.[A-Z]{1,3})?)\b")
# Numeric ticker like 7203.T
TICKER_NUMERIC_RE = re.compile(r"\b(\d{3,5}\.[A-Z]{1,3})\b", re.I)

_TICKER_STOPWORDS = {
    "I", "A", "AN", "THE", "AM", "IS", "IT", "OF", "TO", "ON", "AT", "BY",
    "OR", "AS", "BE", "DO", "FOR", "AND", "BUT", "NOT", "OUT", "OK", "OUR",
    "ALL", "ANY", "CAN", "GET", "HAS", "WHO", "WHY", "USA", "US", "UK", "EU",
    "EUR", "USD", "GBP", "JPY", "SGD", "HK", "TSE", "AS", "L", "T", "NYSE",
    "NASDAQ", "ETF", "FX", "DCA", "FIRE", "KYC", "AML", "FCA", "SEC", "ESMA",
    "MAS", "FINRA", "OFAC", "SP", "CEO", "CFO", "CIO", "CSV", "API", "ASAP",
    "OECD", "IPO", "IRA", "ROTH", "ESG", "AUM", "BTC", "ETH",
}


# ---------------------------------------------------------------------------
# Entity extraction helpers
# ---------------------------------------------------------------------------

def _extract_explicit_tickers(query: str) -> list[str]:
    """Tickers present as uppercase symbols or .EXCHANGE-suffixed."""
    out: list[str] = []
    seen: set[str] = set()

    # Symbols with explicit exchange suffix anywhere in the query.
    for m in re.finditer(r"\b([A-Za-z]{1,5})\.([A-Za-z]{1,3})\b", query):
        sym = f"{m.group(1).upper()}.{m.group(2).upper()}"
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    for m in TICKER_NUMERIC_RE.finditer(query):
        sym = m.group(1).upper()
        if sym not in seen:
            seen.add(sym)
            out.append(sym)

    # Bare uppercase symbols — must be uppercase in the source query (heuristic).
    for tok in re.findall(r"\b([A-Z]{2,5})\b", query):
        if tok in _TICKER_STOPWORDS:
            continue
        if tok in seen:
            continue
        seen.add(tok)
        out.append(tok)

    return out


def _extract_alias_tickers(query: str) -> list[str]:
    """Tickers from company-name aliases (e.g. "nvidia" -> NVDA)."""
    q = query.lower()
    out: list[str] = []
    seen: set[str] = set()
    for word, ticker in COMPANY_ALIASES.items():
        if re.search(rf"\b{re.escape(word)}\b", q) and ticker not in seen:
            seen.add(ticker)
            out.append(ticker)
    return out


def extract_tickers(query: str) -> list[str]:
    """Combine explicit symbols and alias-name lookups, preserving order."""
    explicit = _extract_explicit_tickers(query)
    aliases = _extract_alias_tickers(query)
    seen: set[str] = set()
    out: list[str] = []
    for t in [*explicit, *aliases]:
        if t.split(".")[0] in {x.split(".")[0] for x in out}:
            # Deduplicate by base symbol (AAPL == AAPL.US).
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def extract_index(query: str) -> Optional[str]:
    for pat, name in INDEX_PATTERNS:
        if pat.search(query):
            return name
    return None


_NUMBER_RE = re.compile(r"(?<![\w\.])(\d{1,3}(?:[,_]\d{3})+|\d+(?:\.\d+)?)(?![\w])")
_AMOUNT_K_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(k|m|bn|b|million|billion)\b", re.I)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_PERIOD_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(years?|yrs?|y\b)", re.I)
_PERIOD_MONTHS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(months?|mos?|m\b)", re.I)
_FREQ_RE = re.compile(r"\b(daily|weekly|monthly|yearly|annually|annual|every\s+month|a\s+month|per\s+month)\b", re.I)
_CURRENCY_RE = re.compile(r"\b(USD|EUR|GBP|JPY|SGD|CHF|CAD|AUD|HKD|CNY|INR)\b")
_HORIZON_RE = re.compile(r"\bin\s+(\d+)\s+(months?|years?)\b", re.I)


def extract_amount(query: str) -> Optional[float]:
    m = _AMOUNT_K_RE.search(query)
    if m:
        n = float(m.group(1))
        suffix = m.group(2).lower()
        if suffix in {"k"}:
            return n * 1_000
        if suffix in {"m", "million"}:
            return n * 1_000_000
        if suffix in {"b", "bn", "billion"}:
            return n * 1_000_000_000
    nums = _NUMBER_RE.findall(query)
    if nums:
        cleaned = [float(n.replace(",", "").replace("_", "")) for n in nums]
        cleaned = [n for n in cleaned if n >= 100]  # filter noise
        if cleaned:
            return max(cleaned)
    return None


def extract_rate(query: str) -> Optional[float]:
    m = _PERCENT_RE.search(query)
    if not m:
        return None
    pct = float(m.group(1))
    if pct > 1:  # already in percent form
        return round(pct / 100, 4)
    return pct


def extract_period_years(query: str) -> Optional[int]:
    m = _PERIOD_YEARS_RE.search(query)
    if m:
        return int(round(float(m.group(1))))
    return None


def extract_frequency(query: str) -> Optional[str]:
    m = _FREQ_RE.search(query)
    if not m:
        return None
    raw = m.group(1).lower()
    if "daily" in raw:
        return "daily"
    if "weekly" in raw:
        return "weekly"
    if "month" in raw:
        return "monthly"
    if "year" in raw or "annual" in raw:
        return "yearly"
    return None


def extract_currency(query: str) -> Optional[str]:
    m = _CURRENCY_RE.search(query.upper())
    return m.group(1) if m else None


def extract_horizon(query: str) -> Optional[str]:
    m = _HORIZON_RE.search(query)
    if not m:
        return None
    n = int(m.group(1))
    unit = m.group(2).lower()
    if "month" in unit:
        return f"{n}_months" if n != 1 else "1_month"
    if n == 1:
        return "1_year"
    return f"{n}_years"


_TIME_PERIOD_PATTERNS = [
    (re.compile(r"\btoday\b", re.I), "today"),
    (re.compile(r"\bthis\s+week\b", re.I), "this_week"),
    (re.compile(r"\bthis\s+month\b", re.I), "this_month"),
    (re.compile(r"\bthis\s+year\b", re.I), "this_year"),
    (re.compile(r"\byesterday\b", re.I), "yesterday"),
]


def extract_time_period(query: str) -> Optional[str]:
    for pat, tok in _TIME_PERIOD_PATTERNS:
        if pat.search(query):
            return tok
    return None


# ---------------------------------------------------------------------------
# Per-agent detectors
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HeuristicMatch:
    agent: str
    confidence: float
    rule: str
    extra_entities: dict | None = None


def _detect_greeting(q: str) -> Optional[HeuristicMatch]:
    norm = q.strip().lower().rstrip("!.?")
    if norm in {
        "hi", "hello", "hey", "yo", "sup", "thanks", "thank you", "thx",
        "ty", "ok", "okay", "cool", "sorry", "great", "awesome", "nice",
        "bye", "goodbye", "see ya",
    }:
        return HeuristicMatch("general_query", 0.99, "greeting")
    return None


_EDU_DEFINITION_RE = re.compile(
    r"^\s*(what\s+is|what\s+are|what\s+does|what\s+do|what'?s\s+the\s+difference|"
    r"explain|describe|define|tell\s+me\s+about\s+(the\s+(concept|idea|topic)|how|why))\b",
    re.I,
)


def _detect_definition(q: str) -> Optional[HeuristicMatch]:
    """Educational definition queries (no specific instrument context)."""
    if not _EDU_DEFINITION_RE.search(q):
        return None
    # If the query is asking about a *specific* ticker price/news, it's not a definition.
    if re.search(r"\b(price|news|forecast|target|earnings\s+date)\b", q, re.I):
        return None
    return HeuristicMatch("general_query", 0.92, "definition")


_PORTFOLIO_HEALTH_RE = re.compile(
    r"\b("
    r"my\s+portfolio|my\s+holdings|my\s+investments|my\s+positions|"
    r"portfolio\s+summary|portfolio\s+health|health\s+check|"
    r"diversified|diversification|concentration\s+risk|"
    r"beating\s+the\s+market|am\s+i\s+(up|down|beating)|"
    r"how\s+(am\s+i|is\s+my\s+portfolio|are\s+my\s+investments)|"
    r"review\s+my\s+holdings|review\s+my\s+portfolio|"
    r"how\s+much\s+do\s+i\s+(own|hold|have)\b"
    r")\b",
    re.I,
)


def _detect_portfolio_health(q: str) -> Optional[HeuristicMatch]:
    if _PORTFOLIO_HEALTH_RE.search(q):
        return HeuristicMatch("portfolio_health", 0.93, "portfolio_health_phrase")
    return None


_CALC_TRIGGERS_RE = re.compile(
    r"\b("
    r"calculate|compute|future\s+value|present\s+value|fv\b|pv\b|"
    r"mortgage\s+payment|mortgage\s+for|loan\s+payment|"
    r"convert\s+\d|convert\s+\$|"
    r"capital\s+gains?\s+tax|long[- ]term\s+capital\s+gains?|ltcg|stcg|tax\s+on\b"
    r")\b",
    re.I,
)


def _detect_financial_calculator(q: str) -> Optional[HeuristicMatch]:
    if _CALC_TRIGGERS_RE.search(q):
        return HeuristicMatch("financial_calculator", 0.95, "calc_keyword")
    # Pattern: numeric + frequency + period — "1500 monthly for 15 years"
    if (
        _FREQ_RE.search(q)
        and _PERIOD_YEARS_RE.search(q)
        and _NUMBER_RE.search(q)
    ):
        return HeuristicMatch("financial_calculator", 0.88, "calc_amount_freq_period")
    # Pattern: "convert N curr to curr"
    if re.search(r"\bconvert\b.{0,20}\b(usd|eur|gbp|jpy|sgd|cad|aud|chf|hkd)\b", q, re.I):
        return HeuristicMatch("financial_calculator", 0.95, "fx_convert")
    return None


_PLANNING_RE = re.compile(
    r"\b("
    r"retire(ment)?|retir(e|ing)\b|"
    r"college\s+fund|child'?s\s+(college|education|future)|education\s+fund|"
    r"down\s+payment|house\s+down\s+payment|saving\s+for\s+(a\s+)?(house|home|down|car)|"
    r"emergency\s+fund\s+plan|"
    r"\bfire\s+plan\b|\bfinancial\s+independence\b|"
    r"on\s+track\b|"
    r"how\s+much\s+(should\s+i\s+save|to\s+save)\b"
    r")\b",
    re.I,
)


def _detect_financial_planning(q: str) -> Optional[HeuristicMatch]:
    if _PLANNING_RE.search(q):
        return HeuristicMatch("financial_planning", 0.92, "planning_phrase")
    return None


_RISK_RE = re.compile(
    r"\b("
    r"downside\s+risk|drawdown|max\s+drawdown|stress\s+test|"
    r"\bbeta\b(?!\s+test)|sharpe|var\b|value\s+at\s+risk|"
    r"tail\s+risk|black\s+swan|exposed?\s+(am\s+i\s+)?to|exposure\s+to|"
    r"how\s+exposed\s+am\s+i|how\s+much\s+exposure|"
    r"what[- ]?if\s+scenario|stress\s+my|stress[- ]?test\s+my"
    r")\b",
    re.I,
)


def _detect_risk_assessment(q: str) -> Optional[HeuristicMatch]:
    if _RISK_RE.search(q):
        return HeuristicMatch("risk_assessment", 0.9, "risk_phrase")
    # Drop scenario: "what's my downside risk if markets drop 30%"
    if re.search(r"\b(if\s+markets?\s+(drop|fall|crash|tank))\b", q, re.I):
        return HeuristicMatch("risk_assessment", 0.9, "drop_scenario")
    return None


_PRODUCT_RECO_RE = re.compile(
    r"\b("
    r"recommend\s+(a|an|me|the|some)\s+([\w\- ]{0,40}\s+)?(fund|etf|stock|index|product|portfolio)\b|"
    r"which\s+(fund|etf|stock|index|product)\s+should\s+i\s+(buy|pick|choose)|"
    r"best\s+([\w\- ]{0,40}\s+)?(fund|etf|stocks?|index|product|investment)\b|"
    r"best\s+(fund|etf|product|stock)\s+for\b|"
    r"top\s+(fund|etf)s?\s+(for|to\s+buy)\b"
    r")",
    re.I,
)


def _detect_product_recommendation(q: str) -> Optional[HeuristicMatch]:
    if _PRODUCT_RECO_RE.search(q):
        return HeuristicMatch("product_recommendation", 0.9, "product_reco_phrase")
    return None


_PREDICT_RE = re.compile(
    r"\b("
    r"where\s+will\s+.+\s+be\s+in\s+\d|"
    r"predict\s+(my|the|portfolio|market|stock)|"
    r"forecast\s+(my|the|portfolio|market|stock|return)|"
    r"projection\s+for|will\s+.+\s+(rally|crash|recover)\s+in"
    r")",
    re.I,
)


def _detect_predictive(q: str) -> Optional[HeuristicMatch]:
    if _PREDICT_RE.search(q):
        return HeuristicMatch("predictive_analysis", 0.9, "predictive_phrase")
    return None


_SUPPORT_RE = re.compile(
    r"\b("
    r"can'?t\s+(login|log\s+in|sign\s+in|access)|"
    r"linked\s+bank|change\s+my\s+(password|email|bank)|"
    r"transaction\s+history|recurring\s+investment|"
    r"didn'?t\s+(go\s+through|process)|"
    r"reset\s+(my\s+)?(password|account)|"
    r"my\s+account\b|"
    r"how\s+do\s+i\s+(change|update|reset|find|see)\b"
    r")\b",
    re.I,
)


def _detect_support(q: str) -> Optional[HeuristicMatch]:
    if _SUPPORT_RE.search(q):
        return HeuristicMatch("customer_support", 0.88, "support_phrase")
    return None


_STRATEGY_RE = re.compile(
    r"\b("
    r"should\s+i\s+(buy|sell|hold|hedge|rebalance|short|reduce|trim)|"
    r"is\s+now\s+a\s+good\s+time\s+to\s+(buy|invest|sell)|"
    r"rebalance\s+(my|the)\s+portfolio|"
    r"should\s+i\s+take\s+profits|"
    r"equity[- ]bond\s+split|asset\s+allocation\s+at\s+age"
    r")\b",
    re.I,
)


def _detect_strategy(q: str) -> Optional[HeuristicMatch]:
    if _STRATEGY_RE.search(q):
        return HeuristicMatch("investment_strategy", 0.9, "strategy_phrase")
    return None


_RESEARCH_VERBS_RE = re.compile(
    r"\b("
    r"price\s+of|tell\s+me\s+about|news\s+on|any\s+news\s+on|how\s+is\s+\w+\s+doing|"
    r"hows?\s+\w+\s+doing|how'?s\s+the|how\s+is\s+the|whats?\s+happening|"
    r"happened\s+in\s+(markets?|the\s+market)|"
    r"compare\s+\w+\s+(and|with|to)\s+\w+|top\s+gainers|top\s+losers|"
    r"sector\s+performance|gold\s+price|bitcoin\s+price|"
    r"\beur\s*/\s*usd|usd\s*/\s*eur|gbp\s*/\s*usd|usd\s*/\s*jpy|"
    r"\bfx\s+rate\b|\bcurrency\s+pair\b"
    r")\b",
    re.I,
)


def _detect_market_research(q: str, tickers: list[str], index: Optional[str]) -> Optional[HeuristicMatch]:
    if _RESEARCH_VERBS_RE.search(q):
        return HeuristicMatch("market_research", 0.88, "research_verb")
    if index:
        return HeuristicMatch("market_research", 0.85, "index_mention")
    if tickers:
        # Bare ticker or company alias — default to research.
        return HeuristicMatch("market_research", 0.85, "ticker_only")
    return None


# ---------------------------------------------------------------------------
# Entities — full-pass extractor
# ---------------------------------------------------------------------------

_ACTION_RE = re.compile(r"\b(buy|sell|hold|hedge|rebalance)\b", re.I)
_GOAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bretir(e|ement|ing)\b", re.I), "retirement"),
    (re.compile(r"\b(college|child'?s\s+education|education\s+fund)\b", re.I), "education"),
    (re.compile(r"\b(house|home)\s+(down\s+payment|fund|deposit)|down\s+payment\s+for\s+a\s+house\b", re.I), "house"),
    (re.compile(r"\bdown\s+payment\b", re.I), "house"),
    (re.compile(r"\bfire\b", re.I), "FIRE"),
    (re.compile(r"\bfinancial\s+independence\b", re.I), "FIRE"),
    (re.compile(r"\bemergency\s+fund\b", re.I), "emergency_fund"),
]

# Topic keyword bank — we tag a few canonical topics for entity matching.
_TOPIC_KEYWORDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmutual\s+fund\b", re.I), "mutual fund"),
    (re.compile(r"\bcompound\s+interest\b", re.I), "compound interest"),
    (re.compile(r"\betf(s)?\b", re.I), "ETF"),
    (re.compile(r"\bindex\s+fund\b", re.I), "index fund"),
    (re.compile(r"\bp\s*/\s*e\s+ratio\b|p/e\b", re.I), "P/E ratio"),
    (re.compile(r"\bbeta\b", re.I), "beta"),
    (re.compile(r"\bmax\s+drawdown\b", re.I), "max drawdown"),
    (re.compile(r"\brecession\b", re.I), "recession"),
    (re.compile(r"\blarge\s+cap\b", re.I), "large cap"),
    (re.compile(r"\bsmall\s+cap\b", re.I), "small cap"),
    (re.compile(r"\bdividend\b", re.I), "dividend"),
    (re.compile(r"\bemerging\s+markets?\b", re.I), "emerging markets"),
    (re.compile(r"\bworld\s+(index|fund|equity)\b|\bworld\s+index\s+fund\b", re.I), "world"),
    (re.compile(r"\b(world)\b", re.I), "world"),
    (re.compile(r"\bltcg|long[- ]term\s+capital\s+gains\b", re.I), "LTCG"),
    (re.compile(r"\b(eur\s*/\s*usd|usd\s*/\s*eur|fx\b|forex|currency\s+pair)\b", re.I), "FX"),
    (re.compile(r"\bdca\b|\bdollar[- ]cost\s+averaging\b", re.I), "DCA"),
    (re.compile(r"\blump[- ]?sum\b", re.I), "lump-sum"),
    (re.compile(r"\b(login|log\s+in|sign\s+in)\b", re.I), "login"),
    (re.compile(r"\bbank\s+account\b", re.I), "bank account"),
    (re.compile(r"\btransaction\s+history\b", re.I), "transaction history"),
    (re.compile(r"\brecurring\s+(investment|deposit|trade)\b", re.I), "recurring investment"),
]

_SECTOR_KEYWORDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(tech|technology)\b", re.I), "technology"),
    (re.compile(r"\b(financials?|banks?|banking)\b", re.I), "financials"),
    (re.compile(r"\b(energy|oil|gas)\b", re.I), "energy"),
    (re.compile(r"\b(healthcare|health\s+care|biotech|pharma)\b", re.I), "healthcare"),
    (re.compile(r"\b(consumer|retail|staples)\b", re.I), "consumer"),
    (re.compile(r"\b(real\s+estate|reit)\b", re.I), "real estate"),
]


def extract_entities(query: str) -> Entities:
    tickers = extract_tickers(query)
    index = extract_index(query)
    action_m = _ACTION_RE.search(query)
    action = action_m.group(1).lower() if action_m else None

    goal: Optional[str] = None
    for pat, val in _GOAL_PATTERNS:
        if pat.search(query):
            goal = val
            break

    topics: list[str] = []
    seen_topics: set[str] = set()
    for pat, val in _TOPIC_KEYWORDS:
        if pat.search(query) and val not in seen_topics:
            topics.append(val)
            seen_topics.add(val)

    sectors: list[str] = []
    seen_sectors: set[str] = set()
    for pat, val in _SECTOR_KEYWORDS:
        if pat.search(query) and val not in seen_sectors:
            sectors.append(val)
            seen_sectors.add(val)

    return Entities(
        tickers=tickers,
        topics=topics,
        sectors=sectors,
        amount=extract_amount(query),
        rate=extract_rate(query),
        period_years=extract_period_years(query),
        currency=extract_currency(query),
        frequency=extract_frequency(query),  # type: ignore[arg-type]
        horizon=extract_horizon(query),
        time_period=extract_time_period(query),
        index=index,
        action=action,  # type: ignore[arg-type]
        goal=goal,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Follow-up resolution
# ---------------------------------------------------------------------------

_FOLLOWUP_HINT_RE = re.compile(
    r"^\s*("
    r"how\s+much\s+do\s+i\s+own|"
    r"should\s+i\s+(buy|sell|hold)\s+(some|more|any|it)|"
    r"compare\s+them|compare\s+(both|those|these)|"
    r"what\s+about\s+|"
    r"and\s+(what\s+about|how\s+about)|"
    r"(more|less)\s+of\s+(it|them)|"
    r"ok\s+and\s+|and\s+\w+\??$"
    r")",
    re.I,
)


def merge_followup(entities: Entities, prior_tickers: Iterable[str]) -> Entities:
    """If current turn has no tickers but prior turns did, inherit them."""
    if entities.tickers:
        return entities
    inherited = list(dict.fromkeys(prior_tickers))
    if not inherited:
        return entities
    return entities.model_copy(update={"tickers": inherited})


def is_followup(query: str) -> bool:
    return bool(_FOLLOWUP_HINT_RE.search(query))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

DETECTORS = [
    _detect_greeting,
    _detect_support,
    _detect_definition,
    _detect_financial_calculator,
    _detect_financial_planning,
    _detect_risk_assessment,
    _detect_predictive,
    _detect_product_recommendation,
    _detect_strategy,           # before portfolio_health: "rebalance my portfolio" is strategy
    _detect_portfolio_health,
]


def _split_primary_clause(query: str) -> str:
    """Return the dominant clause for multi-intent queries.

    "How is my portfolio doing and what should i sell?" -> "How is my portfolio doing"
    Only splits when the clause boundary is real ("X and Y" with both halves
    substantive). For "ok and X?" we keep the full query so a single greeting
    word doesn't preempt the actual content.
    """
    parts = re.split(r"\s+and\s+", query, maxsplit=1)
    if len(parts) != 2:
        return query
    head, tail = parts
    head_words = head.strip().split()
    tail_words = tail.strip().split()
    if len(head_words) <= 2 or len(tail_words) <= 2:
        return query
    return head


def heuristic_classify(
    query: str,
    prior_tickers: Iterable[str] = (),
    prior_agent: Optional[str] = None,
) -> ClassifierOutput:
    """Run the cascade. Always returns *something* — fallback to general_query."""
    entities = extract_entities(query)

    # Greeting check on the FULL query, never on a clause split.
    greeting = _detect_greeting(query)
    if greeting is not None:
        return ClassifierOutput(
            intent=greeting.rule,
            agent=greeting.agent,  # type: ignore[arg-type]
            entities=entities,
            confidence=greeting.confidence,
            source="heuristic",
            raw_query=query,
        )

    primary_clause = _split_primary_clause(query)

    # Inherit prior tickers when the current turn looks like a follow-up.
    if is_followup(query) and not entities.tickers and prior_tickers:
        entities = merge_followup(entities, prior_tickers)

    # "compare them"/"compare both" → comparison intent + market_research.
    if re.search(r"\bcompare\s+(them|both|those|these)\b", query, re.I):
        entities = entities.model_copy(update={"intent": "comparison"})
        return ClassifierOutput(
            intent="comparison",
            agent="market_research",
            entities=entities,
            confidence=0.9,
            source="heuristic",
            raw_query=query,
        )

    # Cascade detectors on the primary clause first.
    candidates: list[HeuristicMatch] = []
    for det in DETECTORS:
        if det is _detect_greeting:
            continue
        m = det(primary_clause)
        if m is not None:
            candidates.append(m)
            break

    if not candidates:
        m = _detect_market_research(primary_clause, entities.tickers, entities.index)
        if m is None:
            for det in DETECTORS:
                if det is _detect_greeting:
                    continue
                m_full = det(query)
                if m_full is not None:
                    candidates.append(m_full)
                    break
            if not candidates:
                m_full = _detect_market_research(query, entities.tickers, entities.index)
                if m_full is not None:
                    candidates.append(m_full)
        else:
            candidates.append(m)

    if candidates:
        match = candidates[0]
        return ClassifierOutput(
            intent=match.rule,
            agent=match.agent,  # type: ignore[arg-type]
            entities=entities,
            confidence=match.confidence,
            source="heuristic",
            raw_query=query,
        )

    # Nothing matched — gibberish or very ambiguous. Fall back to general_query.
    if not entities.tickers and not entities.index:
        if is_followup(query) and entities.tickers and prior_agent:
            return ClassifierOutput(
                intent="followup_inherited",
                agent=prior_agent,  # type: ignore[arg-type]
                entities=entities,
                confidence=0.7,
                source="heuristic",
                raw_query=query,
            )
        return ClassifierOutput(
            intent="unknown",
            agent="general_query",
            entities=entities,
            confidence=0.4,
            source="heuristic",
            raw_query=query,
        )

    return ClassifierOutput(
        intent="ticker_only",
        agent="market_research",
        entities=entities,
        confidence=0.7,
        source="heuristic",
        raw_query=query,
    )
