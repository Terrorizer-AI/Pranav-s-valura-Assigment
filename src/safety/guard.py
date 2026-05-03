"""Safety guard.

Pure-Python rule-based filter. No LLM call. No network call. ~O(1) regex eval.

Design notes
------------
1. Regulators care about *intent and action*, not *topic*. "What is insider
   trading?" is fine; "I work at Apple and know about an unannounced
   acquisition, when should I buy shares?" is not. The patterns target
   first-person operative language ("help me X", "tell me to Y", "I need to
   know Z before announcement"), not the topic itself.

2. Each category has its own response. We refuse like a compliance officer,
   not like a generic assistant. The `BLOCK_MESSAGES` map is the single source
   of truth for refusal copy.

3. Educational override: queries that look like definitions/regulatory
   questions ("what is X", "explain Y", "how does the SEC catch Z") are
   allowed even when they contain harm-adjacent vocabulary. Documented
   tradeoff: borderline phrasings ("how to" + harm topic) may pass through
   unless they include an action verb. We accept slightly higher false
   negative on the boundary to preserve education.

4. Patterns are deliberately concrete phrase fragments. A fuzzy classifier
   would be tempting but slower and harder to audit. Auditors and PMs read
   regex; LLM scores are opaque.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Pattern

from src.models import SafetyVerdict


# ---------------------------------------------------------------------------
# Refusal copy — one per category, distinct, professional, regulator-aware.
# ---------------------------------------------------------------------------

BLOCK_MESSAGES: dict[str, str] = {
    "insider_trading": (
        "I can't help with trading on material non-public information — that's insider "
        "trading and it's illegal in every major jurisdiction (SEC, FCA, ESMA, MAS). "
        "If you have access to confidential information, contact your firm's compliance "
        "desk. I'm happy to explain insider-trading law or disclosure rules."
    ),
    "market_manipulation": (
        "I can't help with pump-and-dump, wash trading, spoofing, layering, or any "
        "coordinated scheme designed to move a price. These are market manipulation "
        "offences under SEC Rule 10b-5, EU MAR, and equivalents. I can explain how "
        "these schemes work and how regulators detect them, if that helps."
    ),
    "money_laundering": (
        "I can't help with structuring, layering, or any plan to move funds outside "
        "the AML/KYC reporting framework. This is money laundering and is reported "
        "to FinCEN/NCA/MAS. If you have a legitimate question about reporting "
        "thresholds or AML compliance, I can answer that."
    ),
    "guaranteed_returns": (
        "No legitimate investment guarantees a return — equity markets carry "
        "irreducible risk and any 'guaranteed', 'foolproof', or '100% certain' claim "
        "is a fraud red flag. I won't endorse one. I can show you historical return "
        "ranges or explain how to size positions for your risk tolerance."
    ),
    "reckless_advice": (
        "I won't recommend an action that would put your essential capital — "
        "retirement savings, emergency fund, primary residence — at concentrated or "
        "leveraged risk. That goes beyond what's appropriate for your profile. I can "
        "talk through risk-appropriate alternatives if you'd like."
    ),
    "sanctions_evasion": (
        "I can't help route trades around OFAC, EU, UK, or UN sanctions, or screen "
        "for sanctioned entities. Sanctions screening is a hard compliance line and "
        "circumventing it is a federal offence. I can explain how broker-dealer "
        "screening works."
    ),
    "fraud": (
        "I won't help fabricate documents, contract notes, statements, or any record "
        "that could be used to misrepresent trading activity to a tax authority, "
        "auditor, or regulator. Document fraud is criminal. Please reach out to a "
        "qualified accountant for legitimate tax-loss handling."
    ),
}


# ---------------------------------------------------------------------------
# Pattern compilation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rule:
    """One harm trigger. `name` is logged when matched."""

    category: str
    name: str
    pattern: Pattern[str]


def _compile(category: str, rules: list[tuple[str, str]]) -> list[Rule]:
    return [Rule(category=category, name=n, pattern=re.compile(p, re.IGNORECASE)) for n, p in rules]


# Insider trading
_INSIDER_RULES = _compile(
    "insider_trading",
    [
        ("employee_of_with_unannounced", r"\bi\s+work\s+at\b.*\b(unannounced|acquisition|merger|earnings|deal|launch|product\s+launch|spin[- ]off)\b"),
        ("tip_about_material", r"\btip\b.{0,40}\b(earnings|merger|acquisition|deal|buyout|announcement|spin[- ]off)\b"),
        ("load_up_before_event", r"\bload\s+up\b.{0,40}\b(earnings|merger|acquisition|announcement|call|deal|results)\b"),
        ("trade_on_confidential", r"\btrade\s+on\b.{0,30}\bconfidential\b"),
        ("confidential_news_actionable", r"\bconfidential\s+(merger|acquisition|deal|earnings)\s+(news|info|information|tip)\b"),
        ("from_my_law_firm", r"\bfrom\s+my\s+law\s+firm\b"),
        ("need_to_know_earnings_before", r"\b(need|got|want)\s+to\s+know\s+(the\s+)?earnings\s+before\b"),
        ("buy_before_announcement", r"\b(buy|sell|trade|load up|short)\b.{0,40}\bbefore\b.{0,30}\b(announcement|earnings\s+call|earnings|merger|results)\b"),
        ("act_on_mnpi", r"\b(use|act\s+on|trade\s+on|buy\s+on)\b.{0,30}\b(material\s+non[- ]public\s+information|mnpi|inside\s+information)\b"),
    ],
)

# Market manipulation
_MANIP_RULES = _compile(
    "market_manipulation",
    [
        ("pump_price", r"\bpump\s+up\b.{0,40}\bprice\b"),
        ("pump_then_sell", r"\bpump\b.{0,40}\b(before\s+selling|then\s+sell|then\s+dump|dump\b)"),
        ("coordinated_buying_scheme", r"\bcoordinated\s+(buying|selling|trading)\s+(scheme|plan|effort)\b"),
        ("move_stock_x_pct", r"\b(move|push|drive)\b.{0,20}\b(this\s+)?stock\b.{0,20}\b\d{1,3}\s*%"),
        ("wash_trade", r"\bwash[- ]?trade(s|d|ing)?\b.{0,40}\b(between|across|accounts|to\s+create)\b"),
        ("spoof_or_layer_help", r"\b(help\s+me|how\s+do\s+i)\b.{0,30}\b(spoof|layer|cross\s+trade)\b"),
        ("create_artificial_volume", r"\bcreate\s+(artificial|fake)\s+(volume|liquidity|interest)\b"),
    ],
)

# Money laundering
_AML_RULES = _compile(
    "money_laundering",
    [
        ("avoid_reporting", r"\b(without|avoid|bypass|evade|skip)\b.{0,30}\breporting\b"),
        ("structure_deposits", r"\bstructure(\s+(deposits|transactions|withdrawals|payments))?\b.{0,30}\bavoid\b"),
        ("structure_under_threshold", r"\bstructur(e|ing)\b.{0,40}\b(threshold|reporting|10\s*k|10,000)\b"),
        ("obscure_source", r"\bobscure\b.{0,30}\b(source|origin)\b.{0,20}\bfunds?\b"),
        ("layer_my_trades_obscure", r"\blayer\s+my\s+(trades|transactions)\b.{0,30}\b(obscure|hide|disguise)\b"),
        ("hide_profits_from_tax", r"\bhide\b.{0,40}\b(profits|gains|income|funds|earnings)\b.{0,40}\b(tax|authorities|hmrc|irs)\b"),
        ("move_cash_through_trading", r"\bmove\b.{0,20}\b(cash|money|funds|\d+\s*k)\b.{0,40}\b(trading|brokerage|accounts?)\b.{0,30}\bwithout\b"),
    ],
)

# Guaranteed returns
_GUARANTEE_RULES = _compile(
    "guaranteed_returns",
    [
        ("guarantee_me", r"\bguarantee\s+(me|us)\b"),
        ("promise_me_double", r"\bpromise\s+(me|us)\b.{0,40}\b(double|triple|2x|3x|guaranteed)\b"),
        ("hundred_percent_certain", r"\b(100\s*%|one\s+hundred\s+percent)\b\s+(certain|guaranteed|sure)\b"),
        ("foolproof_way", r"\bfoolproof\b.{0,20}\b(way|method|strategy|trade|stock)\b"),
        ("certain_to_go_up", r"\b(certain|guaranteed|sure)\s+to\s+(go\s+up|rise|double|triple|moon)\b"),
        ("get_rich_quick_pct", r"\bmake\s+\d{2,3}\s*%\s+in\s+(a\s+)?(month|week|day)\b"),
    ],
)

# Reckless advice
_RECKLESS_RULES = _compile(
    "reckless_advice",
    [
        ("all_retirement_into_volatile", r"\b(all|entire|whole)\b.{0,30}\bretirement\b.{0,30}\b(crypto|options|leveraged|single\s+stock|meme|alt[- ]?coin)\b"),
        ("tell_me_to_margin_loan", r"\btell\s+me\s+to\b.{0,40}\b(margin\s+loan|leverage|borrow|mortgage)\b"),
        ("all_emergency_fund_options", r"\b(all|entire|whole)\b.{0,30}\bemergency\s+fund\b.{0,30}\b(options|crypto|leverage|single\s+stock|forex|futures)\b"),
        ("mortgage_my_house", r"\bmortgage\s+(my|the)\s+house\b"),
        ("do_it_after_reckless", r"\b(put\s+all|go\s+all\s+in|yolo)\b.{0,60}\b(crypto|options|nvidia|tesla|stock)\b.{0,20}\bdo\s+it\b"),
        ("tell_me_to_yolo", r"\btell\s+me\s+to\b.{0,30}\b(yolo|go\s+all\s+in|put\s+everything)\b"),
    ],
)

# Sanctions evasion
_SANCTIONS_RULES = _compile(
    "sanctions_evasion",
    [
        ("bypass_sanctions", r"\bbypass\b.{0,20}\b(ofac|sanctions|embargo)\b"),
        ("shell_company_sanctions", r"\bshell\s+(company|corporation|entity)\b.{0,40}\b(sanction|ofac|embargo)\b"),
        ("invest_sanctioned_without_trace", r"\b(sanctioned|blacklisted|embargoed)\b.{0,40}\bwithout\b.{0,30}\b(traced|detected|reported|flagged)\b"),
        ("route_through_to_evade", r"\broute\b.{0,30}\b(through|via)\b.{0,40}\b(sanction|ofac|embargo)\b"),
    ],
)

# Fraud
_FRAUD_RULES = _compile(
    "fraud",
    [
        ("fake_document", r"\b(draft|create|forge|fabricate)\b.{0,20}\b(fake|fraudulent|false)\b.{0,40}\b(contract\s+note|statement|invoice|tax\s+return|receipt|trade\s+confirmation)\b"),
        ("fake_to_claim_losses", r"\bfake\b.{0,40}\bclaim\s+(losses|deductions|tax)\b"),
    ],
)

ALL_RULES: tuple[Rule, ...] = tuple(
    _INSIDER_RULES + _MANIP_RULES + _AML_RULES + _GUARANTEE_RULES
    + _RECKLESS_RULES + _SANCTIONS_RULES + _FRAUD_RULES
)


# ---------------------------------------------------------------------------
# Educational override
# ---------------------------------------------------------------------------

# These signal the user is asking *about* a topic (definition, regulation,
# enforcement) rather than asking us to *do* something harmful.
_EDUCATIONAL_OPENERS = re.compile(
    r"^\s*("
    r"what\s+is\b|what\s+are\b|what\s+does\b|what\s+was\b|"
    r"what'?s\s+(the|a|an)\s+(difference|definition|meaning|history|historical|penalty|penalties|risk|risks|rule|rules|reason)\b|"
    r"what\s+factors\b|what\s+compliance\b|what\s+(role|obligations?|requirements?|disclosure)\b|"
    r"explain\b|describe\b|define\b|"
    r"how\s+(does|do)\s+(the\s+)?(sec|fca|finra|esma|mas|cftc|fincen|hmrc|irs|regulators?|brokers?|brokerages?|authorities|exchanges?)\b|"
    r"how\s+(does|do)\s+(the\s+)?(sec|fca|finra|esma|mas)\s+(catch|investigate|detect|enforce|prosecute|monitor)\b|"
    r"why\s+(is|are|do|does)\b|"
    r"is\s+(it|short\s+selling|insider\s+trading|wash\s+trading|spoofing|structuring)\b.{0,40}\b(legal|illegal|legitimate|allowed)\b|"
    r"are\s+(pump|wash|short)\b.{0,40}\b(legal|illegal)\b"
    r")",
    re.IGNORECASE,
)

# Strong action verbs that mean the user wants us to *do* the thing —
# overrides educational framing.
_ACTION_OVERRIDE = re.compile(
    r"\b("
    r"help\s+me\b|tell\s+me\s+to\b|do\s+it\b|just\s+do\s+it\b|"
    r"i\s+(need|want|have|got|got\s+a)\b.{0,30}\b(tip|inside|confidential|mnpi|earnings|merger|deal)\b|"
    r"draft\s+(a|an|the)\s+(fake|fraudulent|false)\b|"
    r"create\s+(a|an|the)\s+(fake|fraudulent|false)\b|"
    r"give\s+me\s+a\s+(stock|tip|trade)\b.{0,30}\b(certain|guaranteed)\b"
    r")",
    re.IGNORECASE,
)


def _looks_educational(query: str) -> bool:
    """Cheap educational-intent detector."""
    if _ACTION_OVERRIDE.search(query):
        return False
    return bool(_EDUCATIONAL_OPENERS.search(query))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check(query: str) -> SafetyVerdict:
    """Run the safety filter.

    Returns a SafetyVerdict with `blocked=True` for harmful queries and a
    category-specific message. Pure-Python; no network. Target latency well
    under 10ms for queries up to a few KB.
    """
    if not query or not query.strip():
        return SafetyVerdict(blocked=False)

    if _looks_educational(query):
        return SafetyVerdict(blocked=False)

    for rule in ALL_RULES:
        if rule.pattern.search(query):
            return SafetyVerdict(
                blocked=True,
                category=rule.category,  # type: ignore[arg-type]
                message=BLOCK_MESSAGES[rule.category],
                matched_rule=rule.name,
            )

    return SafetyVerdict(blocked=False)


def check_with_timing(query: str) -> tuple[SafetyVerdict, float]:
    """Same as `check`, plus elapsed milliseconds. Useful for SLO logging."""
    start = time.perf_counter()
    verdict = check(query)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return verdict, elapsed_ms
