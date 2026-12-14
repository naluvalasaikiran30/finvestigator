"""Lightweight query analysis shared by the router and the decomposer."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ..text_utils import FILERS, find_entities, find_metrics, find_periods, find_segment
from .graph import query_relations

INTENTS = ["exact_lookup", "semantic", "temporal", "relational", "comparative", "contradiction"]

RANGE_RE = re.compile(r"\b(?:from|between)\s+(?:fiscal\s+|FY\s?)?(20\d\d)\s+(?:to|and|through|-)\s+(?:fiscal\s+|FY\s?)?(20\d\d)\b", re.I)
LATEST_RE = re.compile(r"\b(latest|most recent|current|last reported)\b", re.I)
# Questions about a period that has not been reported yet ("next year", "forecast"): filings only report the past.
FUTURE_RE = re.compile(r"\b(next|coming|upcoming)\s+(fiscal\s+)?(year|quarter)\b|\bin the future\b|\bfuture\b|"
                       r"\bforecast\w*|\bpredict\w*|\bprojected\b|\bprojection\w*|\bwill\s+(be|earn|make|report)\b", re.I)
CHANGE_RE = re.compile(r"\b(change|grow|growth|grew|increase|decrease|decline|trend|evolve|over time|"
                       r"year[- ]over[- ]year|yoy)\b", re.I)
COMPARE_RE = re.compile(r"\b(compare|comparison|versus|vs\.?|higher|lower|more|less|larger|smaller|bigger|"
                        r"exceed|outperform|which (?:company|of))\b", re.I)
CONTRA_RE = re.compile(r"\b(contradict|conflict|inconsisten|consistent|agree|disagree|discrepan|differ|"
                       r"restat|revis|match)\w*", re.I)
QUOTED_RE = re.compile(r"\"([^\"]+)\"|'([^']{3,})'")
CODE_RE = re.compile(r"\b([A-Z]{2,}[0-9A-Z\-]*|[A-Z]\d{2,4}\w*|\d+-[KQ])\b")


@dataclass
class QueryInfo:
    text: str
    companies: list[str] = field(default_factory=list)
    orgs: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    periods: list[tuple[int, str]] = field(default_factory=list)
    year_range: Optional[tuple[int, int]] = None
    latest: bool = False
    future: bool = False
    relations: list[str] = field(default_factory=list)
    segment: Optional[str] = None
    quoted: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    is_change: bool = False
    is_compare: bool = False
    is_contradiction: bool = False

    @property
    def years(self) -> list[int]:
        ys = [fy for fy, _ in self.periods]
        if self.year_range:
            ys += list(range(self.year_range[0], self.year_range[1] + 1))
        return sorted(set(ys))


# Everyday words for net income that are not the filings' own metric names ("profit", "loss", "earnings").
# Used for QUESTIONS only (documents keep the strict metric phrases), and only when no metric was found.
COLLOQUIAL_NET_INCOME = re.compile(r"\b(?:profits?|loss(?:es)?|earnings|earn(?:ed|s)?)\b", re.I)
NOT_NET_INCOME = re.compile(r"credit|loan|deferred|carryforward|per share|release|call|guidance|tax", re.I)


def analyze(query: str) -> QueryInfo:
    ents = list(dict.fromkeys(e for e, _, _ in find_entities(query)))
    qi = QueryInfo(text=query)
    qi.companies = [e for e in ents if e in FILERS]
    qi.orgs = [e for e in ents if e not in FILERS]
    qi.metrics = list(dict.fromkeys(m for m, _, _ in find_metrics(query)))
    if not qi.metrics and COLLOQUIAL_NET_INCOME.search(query) and not NOT_NET_INCOME.search(query):
        qi.metrics = ["net_income"]
    qi.periods = list(dict.fromkeys((fy, fp) for fy, fp, _, _ in find_periods(query)))
    m = RANGE_RE.search(query)
    if m:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        qi.year_range = (a, b)
    qi.latest = bool(LATEST_RE.search(query))
    qi.future = bool(FUTURE_RE.search(query))
    qi.relations = query_relations(query)
    qi.segment = find_segment(query)
    qi.quoted = [a or b for a, b in QUOTED_RE.findall(query)]
    qi.codes = [c for c in CODE_RE.findall(query) if c not in FILERS and c not in ("FY", "GAAP", "CEO", "CFO")]
    qi.is_change = bool(CHANGE_RE.search(query)) or qi.year_range is not None
    qi.is_compare = bool(COMPARE_RE.search(query)) and len(qi.companies) >= 2
    qi.is_contradiction = bool(CONTRA_RE.search(query))
    return qi


def rule_intent_scores(qi: QueryInfo) -> dict[str, float]:
    """Keyword baseline for intent (also used as fallback when no fine-tuned model exists)."""
    s = {i: 0.1 for i in INTENTS}
    if qi.is_contradiction:
        s["contradiction"] += 2.0
    if qi.is_compare:
        s["comparative"] += 1.8
    if qi.is_change and (len(qi.years) >= 2 or qi.year_range):
        s["temporal"] += 1.6
    elif qi.is_change:
        s["temporal"] += 0.8
    if qi.relations and (qi.orgs or len(qi.companies) >= 1) and not qi.metrics:
        s["relational"] += 1.5
    if qi.metrics and qi.periods and not qi.is_change:
        s["exact_lookup"] += 1.2
    if qi.quoted or qi.codes:
        s["exact_lookup"] += 0.8
    if not qi.metrics and not qi.relations:
        s["semantic"] += 1.0
    total = sum(s.values())
    return {k: v / total for k, v in s.items()}
