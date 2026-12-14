"""Shared text utilities: tokenisation, gazetteers, metric synonyms, number/period parsing.

Everything here is deterministic and dependency-free so it can be unit-tested and
explained in the oral examination.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Optional

# --------------------------------------------------------------------------- #
# Entity gazetteer: filers -> ticker; regulators, bank subsidiaries, other orgs -> canonical name
# --------------------------------------------------------------------------- #
FILERS: dict[str, list[str]] = {
    "JPM": ["jpmorgan chase", "jpmorgan chase & co.", "jpmorgan chase & co", "jpmorgan", "jp morgan",
            "j.p. morgan", "jpmorganchase", "jpmc"],
    "BAC": ["bank of america", "bank of america corporation", "bofa"],
    "C": ["citigroup", "citigroup inc.", "citigroup inc", "citi"],
    "WFC": ["wells fargo", "wells fargo & company", "wells fargo & co."],
    "GS": ["goldman sachs", "the goldman sachs group", "goldman sachs group", "goldman"],
    "MS": ["morgan stanley"],
    "USB": ["u.s. bancorp", "us bancorp"],
    "PNC": ["pnc financial services", "pnc"],
    "COF": ["capital one", "capital one financial"],
    "SCHW": ["charles schwab", "schwab"],
}
REGULATORS: dict[str, list[str]] = {
    "Federal Reserve": ["federal reserve", "federal reserve board", "board of governors of the federal reserve system",
                        "frb", "the fed"],
    "OCC": ["office of the comptroller of the currency", "comptroller of the currency", "occ"],
    "FDIC": ["federal deposit insurance corporation", "fdic"],
    "CFPB": ["consumer financial protection bureau", "cfpb"],
    "SEC": ["securities and exchange commission", "sec"],
    "CFTC": ["commodity futures trading commission", "cftc"],
    "FINRA": ["financial industry regulatory authority", "finra"],
    "Basel Committee": ["basel committee", "basel committee on banking supervision"],
    "Financial Stability Board": ["financial stability board", "fsb"],
    "Prudential Regulation Authority": ["prudential regulation authority", "pra"],
    "European Central Bank": ["european central bank", "ecb"],
}
SUBSIDIARIES: dict[str, list[str]] = {
    "JPMorgan Chase Bank, N.A.": ["jpmorgan chase bank, n.a.", "jpmorgan chase bank, national association",
                                  "jpmorgan chase bank"],
    "J.P. Morgan Securities LLC": ["j.p. morgan securities llc", "jpmorgan securities"],
    "Chase": ["chase"],
    "Bank of America, N.A.": ["bank of america, n.a.", "bank of america, national association", "bana"],
    "Merrill": ["merrill lynch", "merrill", "bofa securities"],
    "Citibank, N.A.": ["citibank, n.a.", "citibank"],
    "Banamex": ["banamex"],
    "Wells Fargo Bank, N.A.": ["wells fargo bank, n.a.", "wells fargo bank, national association", "wells fargo bank"],
    "Goldman Sachs Bank USA": ["goldman sachs bank usa", "gs bank usa"],
    "Marcus": ["marcus by goldman sachs", "marcus"],
}
OTHER_ORGS: dict[str, list[str]] = {
    "First Republic": ["first republic bank", "first republic"],
    "Apple": ["apple inc", "apple"],
    "General Motors": ["general motors", "gm"],
    "Amazon": ["amazon"],
    "GreenSky": ["greensky"],
    "NextCapital": ["nextcapital"],
    "Silicon Valley Bank": ["silicon valley bank", "svb"],
    "Signature Bank": ["signature bank"],
    "Credit Suisse": ["credit suisse"],
    "UBS": ["ubs"],
    "Barclays": ["barclays"],
    "HSBC": ["hsbc"],
    "Deutsche Bank": ["deutsche bank"],
    "Visa": ["visa"],
    "Mastercard": ["mastercard"],
}

DISPLAY = {"JPM": "JPMorgan Chase", "BAC": "Bank of America", "C": "Citigroup", "WFC": "Wells Fargo",
           "GS": "Goldman Sachs", "MS": "Morgan Stanley", "USB": "U.S. Bancorp", "PNC": "PNC",
           "COF": "Capital One", "SCHW": "Charles Schwab"}

def _flex(phrase: str) -> str:
    """Escape a phrase for regex but let any whitespace (incl. line breaks from PDFs/HTML) match between words."""
    return r"\s+".join(re.escape(w) for w in phrase.split())


ALIAS_TO_ENTITY: dict[str, str] = {}
for _t, _aliases in {**FILERS, **REGULATORS, **SUBSIDIARIES, **OTHER_ORGS}.items():
    for _a in _aliases:
        ALIAS_TO_ENTITY[_a] = _t
TICKER_ALIASES = {t.lower(): t for t in FILERS if len(t) >= 3}     # "JPM", "BAC", "WFC" (never "C"/"GS")
for _a, _t in TICKER_ALIASES.items():
    ALIAS_TO_ENTITY.setdefault(_a, _t)
# longest aliases first so "bank of america, n.a." (subsidiary) wins over "bank of america" (parent)
_ALIAS_RE = re.compile(
    r"(?<![\w.])(" + "|".join(_flex(a) for a in sorted(ALIAS_TO_ENTITY, key=len, reverse=True)) + r")(?![\w])",
    re.IGNORECASE,
)
# short / ambiguous aliases only count when written in capitals ("the Fed", "SEC", "OCC", "Apple", "Chase")
_CASE_SENSITIVE = {"sec", "occ", "fdic", "cfpb", "frb", "fsb", "pra", "ecb", "cftc", "finra", "gm", "ubs", "svb",
                   "apple", "chase", "marcus", "merrill", "citi", "goldman", "visa", "amazon", "bana", "pnc",
                   "schwab", "the fed", "jpmc", "hsbc"}


def find_entities(text: str) -> list[tuple[str, int, int]]:
    """Return [(canonical_entity, start, end)] for gazetteer matches."""
    out = []
    for m in _ALIAS_RE.finditer(text):
        surface = " ".join(m.group(0).split())
        low = surface.lower()
        if low in TICKER_ALIASES and not surface.isupper():
            continue
        if low in _CASE_SENSITIVE and not surface[0].isupper() and not (low == "the fed" and "Fed" in surface):
            continue
        if low in ("sec", "occ", "fdic", "cfpb", "pra", "ecb", "fsb", "frb", "gm", "ubs", "svb") and not surface.isupper():
            continue
        out.append((ALIAS_TO_ENTITY[low], m.start(), m.end()))
    return out


def canonical_entity(name: str) -> str:
    return ALIAS_TO_ENTITY.get(name.strip().lower().rstrip("."), ALIAS_TO_ENTITY.get(name.strip().lower(), name.strip()))


def entity_kind(e: str) -> str:
    if e in FILERS:
        return "filer"
    if e in REGULATORS:
        return "regulator"
    if e in SUBSIDIARIES:
        return "subsidiary"
    return "org"


def companies_in(text: str) -> list[str]:
    """Unique filer tickers mentioned in text, in order of appearance."""
    seen: list[str] = []
    for ent, _, _ in find_entities(text):
        if ent in FILERS and ent not in seen:
            seen.append(ent)
    return seen


# --------------------------------------------------------------------------- #
# Metric synonyms (terminology normalisation) and XBRL concept mapping (US GAAP, banks)
# Several XBRL concepts per metric: the first one a bank actually reports is used.
# --------------------------------------------------------------------------- #
METRICS: dict[str, dict] = {
    "revenue": {
        "phrases": ["total net revenue", "total net revenues", "net revenue", "net revenues", "total revenue",
                    "revenue, net of interest expense", "total revenue, net of interest expense", "revenues",
                    "revenue", "managed revenue"],
        "xbrl": ["Revenues", "RevenuesNetOfInterestExpense"], "unit": "USD"},
    "net_interest_income": {
        "phrases": ["net interest income", "nii"],
        "xbrl": ["InterestIncomeExpenseNet", "InterestIncomeExpenseAfterProvisionForLoanLoss"], "unit": "USD"},
    "noninterest_income": {
        "phrases": ["noninterest income", "non-interest income", "noninterest revenue", "total noninterest revenue",
                    "total noninterest income", "non-interest revenue"],
        "xbrl": ["NoninterestIncome"], "unit": "USD"},
    "noninterest_expense": {
        "phrases": ["noninterest expense", "non-interest expense", "total noninterest expense", "operating expenses",
                    "total operating expenses"],
        "xbrl": ["NoninterestExpense", "OperatingExpenses"], "unit": "USD"},
    "provision_credit_losses": {
        "phrases": ["provision for credit losses", "provision for loan losses", "provision for loan and lease losses",
                    "credit loss provision", "provisions for credit losses"],
        "xbrl": ["ProvisionForLoanLeaseAndOtherLosses", "ProvisionForLoanAndLeaseLosses",
                 "FinancingReceivableCreditLossExpenseReversal", "ProvisionForCreditLosses"], "unit": "USD"},
    "net_income": {
        "phrases": ["net income", "net loss", "net earnings", "net income (loss)"],
        "xbrl": ["NetIncomeLoss", "ProfitLoss"], "unit": "USD"},
    "net_income_common": {
        "phrases": ["net income applicable to common stockholders", "net income applicable to common shareholders",
                    "net income available to common stockholders", "net income available to common shareholders",
                    "net income applicable to common equity"],
        "xbrl": ["NetIncomeLossAvailableToCommonStockholdersBasic"], "unit": "USD"},
    "eps_diluted": {
        "phrases": ["diluted earnings per share", "earnings per diluted share", "diluted earnings per common share",
                    "per diluted share", "diluted eps", "diluted net income per share"],
        "xbrl": ["EarningsPerShareDiluted"], "unit": "USD/share"},
    "total_assets": {"phrases": ["total assets"], "xbrl": ["Assets"], "unit": "USD"},
    "deposits": {"phrases": ["total deposits", "deposits"], "xbrl": ["Deposits"], "unit": "USD"},
    "loans": {
        "phrases": ["total loans", "loans, net", "net loans", "total loans and leases", "loans and leases"],
        "xbrl": ["LoansAndLeasesReceivableNetReportedAmount",
                 "FinancingReceivableExcludingAccruedInterestAfterAllowanceForCreditLoss",
                 "LoansAndLeasesReceivableNetOfDeferredIncome"], "unit": "USD"},
    "allowance_credit_losses": {
        "phrases": ["allowance for credit losses", "allowance for loan losses", "allowance for loan and lease losses"],
        "xbrl": ["FinancingReceivableAllowanceForCreditLossExcludingAccruedInterest",
                 "FinancingReceivableAllowanceForCreditLosses", "LoansAndLeasesReceivableAllowance"], "unit": "USD"},
    "stockholders_equity": {
        "phrases": ["total stockholders' equity", "total stockholders equity", "stockholders' equity",
                    "total shareholders' equity", "total equity"],
        "xbrl": ["StockholdersEquity"], "unit": "USD"},
    "long_term_debt": {"phrases": ["long-term debt"], "xbrl": ["LongTermDebt", "LongTermDebtNoncurrent"],
                       "unit": "USD"},
    # ratios: reported in text only (no standard US-GAAP XBRL concept)
    "cet1_ratio": {"phrases": ["common equity tier 1 capital ratio", "cet1 capital ratio", "cet1 ratio",
                               "common equity tier 1 ratio", "standardized cet1 ratio"], "xbrl": [], "unit": "percent"},
    "roe": {"phrases": ["return on equity", "return on average common equity", "roe"], "xbrl": [], "unit": "percent"},
    "rotce": {"phrases": ["return on tangible common equity", "return on average tangible common equity", "rotce"],
              "xbrl": [], "unit": "percent"},
    "efficiency_ratio": {"phrases": ["efficiency ratio", "overhead ratio"], "xbrl": [], "unit": "percent"},
    "net_interest_margin": {"phrases": ["net interest margin", "nim"], "xbrl": [], "unit": "percent"},
}
METRIC_LABEL = {"revenue": "total net revenue", "net_interest_income": "net interest income",
                "noninterest_income": "noninterest income", "noninterest_expense": "noninterest expense",
                "provision_credit_losses": "provision for credit losses", "net_income": "net income",
                "net_income_common": "net income applicable to common stockholders", "eps_diluted": "diluted EPS",
                "total_assets": "total assets", "deposits": "total deposits", "loans": "total loans",
                "allowance_credit_losses": "allowance for credit losses",
                "stockholders_equity": "stockholders' equity", "long_term_debt": "long-term debt",
                "cet1_ratio": "CET1 capital ratio", "roe": "return on equity", "rotce": "ROTCE",
                "efficiency_ratio": "efficiency ratio", "net_interest_margin": "net interest margin"}


def metric_label(m: str) -> str:
    return METRIC_LABEL.get(m, m.replace("_", " "))


PHRASE_TO_METRIC = {p: m for m, d in METRICS.items() for p in d["phrases"]}
XBRL_TO_METRIC = {c: m for m, d in METRICS.items() for c in d["xbrl"]}
_METRIC_RE = re.compile(
    r"\b(" + "|".join(_flex(p) for p in sorted(PHRASE_TO_METRIC, key=len, reverse=True)) + r")(?![\w])",
    re.IGNORECASE,
)
_UPPER_ONLY_METRICS = {"nii", "nim", "roe", "rotce"}


def find_metrics(text: str) -> list[tuple[str, int, int]]:
    out = []
    for m in _METRIC_RE.finditer(text):
        s = " ".join(m.group(0).split())
        if s.lower() in _UPPER_ONLY_METRICS and not s.isupper():
            continue
        out.append((PHRASE_TO_METRIC[s.lower()], m.start(), m.end()))
    return out


# Business segments and portfolio qualifiers (-> claim scope). Only specific multi-word names, so that
# generic words like "banking" or "markets" do not create false scopes.
SEGMENTS = [
    # JPMorgan Chase
    "consumer & community banking", "consumer and community banking", "commercial & investment bank",
    "commercial and investment bank", "corporate & investment bank", "corporate and investment bank",
    "asset & wealth management", "asset and wealth management", "commercial banking", "home lending",
    "card services", "card services & auto",
    # Bank of America
    "consumer banking", "global wealth & investment management", "global wealth and investment management",
    "global banking", "global markets",
    # Citigroup
    "u.s. personal banking", "treasury and trade solutions", "securities services", "institutional clients group",
    "personal banking and wealth management", "legacy franchises", "banking segment", "markets segment",
    "services segment", "wealth segment",
    # Wells Fargo
    "consumer banking and lending", "commercial banking segment", "corporate and investment banking",
    "wealth and investment management",
    # Goldman Sachs
    "global banking & markets", "global banking and markets", "platform solutions",
    # portfolio qualifiers
    "commercial real estate", "credit card", "residential mortgage", "auto loans", "consumer deposits",
    "wholesale deposits", "corporate", "international",
]
_SEGMENT_RE = re.compile(r"\b(" + "|".join(_flex(s) for s in sorted(SEGMENTS, key=len, reverse=True))
                         + r")\b(?:\s+(?:segment|business|market platform|revenue))?", re.IGNORECASE)


def find_segment(text: str) -> Optional[str]:
    m = _SEGMENT_RE.search(text)
    return " ".join(m.group(1).lower().split()) if m else None


# --------------------------------------------------------------------------- #
# Tokenisation for lexical retrieval
# --------------------------------------------------------------------------- #
STOPWORDS = set("""a an the and or of to in on for with by at from as is are was were be been being this that
these those it its into than then there their our we us you your he she they them his her what which who whom
how why when where does do did has have had not no but if so such can could would should will may might shall
about over under between per also any all each other more most some only own same very via""".split())
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("—", "-").replace("–", "-").replace("\xa0", " ")
    return text


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = _TOKEN_RE.findall(normalize(text).lower())
    toks = [t.replace(",", "") for t in toks]
    if keep_stopwords:
        return toks
    return [t for t in toks if t not in STOPWORDS]


def sha256(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8", "ignore")).hexdigest()


# --------------------------------------------------------------------------- #
# Money / number parsing
# --------------------------------------------------------------------------- #
SCALE = {"trillion": 1e12, "billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "mn": 1e6, "m": 1e6,
         "thousand": 1e3, "k": 1e3}
MONEY_RE = re.compile(
    r"\$\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<scale>trillion|billion|million|thousand|bn|mn)?\b",
    re.IGNORECASE,
)


def parse_money(match: re.Match) -> tuple[float, float]:
    """Return (value_in_usd, rounding_precision)."""
    num = match.group("num")
    scale = SCALE.get((match.group("scale") or "").lower(), 1.0)
    decimals = len(num.split(".")[1]) if "." in num else 0
    value = float(num.replace(",", "")) * scale
    precision = 0.5 * (10 ** -decimals) * scale
    return value, precision


def numbers_in(text: str) -> list[float]:
    """All money amounts in text (USD). Used by the numeric verifier."""
    return [parse_money(m)[0] for m in MONEY_RE.finditer(text)]


def values_match(a: float, b: float, rel_tol: float = 0.01, abs_prec: float = 0.0) -> bool:
    if a == b:
        return True
    diff = abs(a - b)
    return diff <= max(rel_tol * max(abs(a), abs(b)), abs_prec)


def fmt_value(v: float, unit: str = "USD") -> str:
    if unit == "USD":
        av = abs(v)
        sign = "-" if v < 0 else ""
        if av >= 1e12:
            return f"{sign}${av / 1e12:,.3f} trillion"
        if av >= 1e9:
            return f"{sign}${av / 1e9:,.2f} billion"
        if av >= 1e6:
            return f"{sign}${av / 1e6:,.1f} million"
        return f"{sign}${av:,.0f}"
    if unit == "USD/share":
        return f"${v:,.2f} per share"
    if unit == "percent":
        return f"{v:.1f}%"
    return f"{v:,.2f} {unit}"


# --------------------------------------------------------------------------- #
# Period parsing
# --------------------------------------------------------------------------- #
_ORD = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4", "1st": "Q1", "2nd": "Q2", "3rd": "Q3",
        "4th": "Q4"}
PERIOD_PATTERNS = [
    # "third quarter of fiscal 2024", "third quarter of fiscal year 2024"
    (re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)[- ]quarter (?:of )?(?:fiscal )?(?:year )?(20\d\d)\b", re.I),
     lambda m: (int(m.group(2)), _ORD[m.group(1).lower()])),
    # "Q3 FY2024", "Q3 fiscal 2024", "Q3 2024"
    (re.compile(r"\bQ([1-4])\s*(?:of\s+)?(?:fiscal\s+(?:year\s+)?|FY\s?'?)?(20\d\d|\d\d)\b", re.I),
     lambda m: (_year(m.group(2)), f"Q{m.group(1)}")),
    # bank style "4Q24", "4Q 2024"
    (re.compile(r"\b([1-4])Q\s?'?(20\d\d|\d\d)\b"), lambda m: (_year(m.group(2)), f"Q{m.group(1)}")),
    # "full-year 2024"
    (re.compile(r"\bfull[- ]year (?:of )?(20\d\d)\b", re.I), lambda m: (int(m.group(1)), "FY")),
    # "fiscal 2024", "fiscal year 2024", "FY2024", "FY24"
    (re.compile(r"\b(?:fiscal\s+(?:year\s+)?|FY\s?'?)(20\d\d|\d\d)\b", re.I), lambda m: (_year(m.group(1)), "FY")),
    # bare years: "in 2024"
    (re.compile(r"\b(20[0-3]\d)\b"), lambda m: (int(m.group(1)), "FY")),
]


def _year(s: str) -> int:
    y = int(s)
    return 2000 + y if y < 100 else y


def find_periods(text: str) -> list[tuple[int, str, int, int]]:
    """[(fiscal_year, period, start, end)], most specific pattern wins for overlapping spans."""
    taken: list[tuple[int, int]] = []
    out = []
    for rx, fn in PERIOD_PATTERNS:
        for m in rx.finditer(text):
            if any(s < m.end() and m.start() < e for s, e in taken):
                continue
            fy, fp = fn(m)
            if 2000 <= fy <= 2035:
                out.append((fy, fp, m.start(), m.end()))
                taken.append((m.start(), m.end()))
    return sorted(out, key=lambda x: x[2])


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"'])|\n{2,}|\n(?=[-•*] )", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]
