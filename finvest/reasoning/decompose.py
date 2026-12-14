"""Rule-based query decomposition into sub-questions + a combination operation.

Deterministic on purpose: every plan can be shown and explained to the examiner, and it cannot
hallucinate sub-questions. Plans:
  compare        >=2 companies x metric           -> one lookup per company (and year)  -> rank/diff
  change         1 company x metric x >=2 years    -> one lookup per year                -> growth %
  shared_rel     >=2 companies x relation          -> one relation lookup per company    -> intersection
  consistency    contradiction question            -> lookups across source types        -> conflict analysis
  single         everything else
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..retrieval.query_analysis import QueryInfo
from ..text_utils import DISPLAY, FILERS, METRICS, metric_label

REL_WORDS = {"REGULATED_BY": "regulators and supervisors", "SUBSIDIARY_OF": "principal subsidiaries",
             "ACQUIRED": "acquisitions", "DIVESTED": "divestitures", "PARTNERS_WITH": "partners",
             "COMPETES_WITH": "competitors", "CUSTOMER_OF": "major clients", "EXECUTIVE_OF": "chief executive officer"}


@dataclass
class SubQuestion:
    text: str
    company: Optional[str] = None
    metric: Optional[str] = None
    fiscal_year: Optional[int] = None
    fiscal_period: Optional[str] = None
    relation: Optional[str] = None


@dataclass
class Plan:
    kind: str
    subs: list[SubQuestion] = field(default_factory=list)
    operation: str = "none"
    note: str = ""


def _name(t: str) -> str:
    return DISPLAY.get(t, t)


def _metric_text(m: str) -> str:
    return metric_label(m)


def decompose(qi: QueryInfo, default_year: Optional[int] = None) -> Plan:
    metric = qi.metrics[0] if qi.metrics else None
    fp = next((p for _, p in qi.periods if p.startswith("Q")), "FY")
    years = qi.years

    if qi.is_contradiction and qi.companies and metric:
        y = years[-1] if years else default_year
        c = qi.companies[0]
        mt = _metric_text(metric)
        subs = [SubQuestion(f"{_name(c)} {mt} fiscal {y} earnings press release", c, metric, y, fp),
                SubQuestion(f"{_name(c)} {mt} fiscal {y} annual report 10-K", c, metric, y, fp),
                SubQuestion(f"{_name(c)} {mt} fiscal year {y} XBRL", c, metric, y, fp)]
        return Plan("consistency", subs, "conflict_analysis", "check the same figure across source types")

    if len(qi.companies) >= 2 and metric:
        ys = years or [default_year]
        if qi.is_change and len(ys) == 1 and ys[0]:
            ys = [ys[0] - 1, ys[0]]
        subs = [SubQuestion(f"What was {_name(c)}'s {_metric_text(metric)} in fiscal {y}?", c, metric, y, fp)
                for c in qi.companies for y in ys]
        op = "compare_growth" if len(ys) >= 2 else "compare"
        return Plan("compare", subs, op, f"{len(qi.companies)} companies x {len(ys)} period(s)")

    if len(qi.companies) == 1 and metric and (len(years) >= 2 or qi.is_change):
        c = qi.companies[0]
        if len(years) >= 2:
            ys = years
        elif years:
            ys = [years[0] - 1, years[0]]
        elif default_year:
            ys = [default_year - 1, default_year]
        else:
            ys = []
        if len(ys) >= 2:
            subs = [SubQuestion(f"What was {_name(c)}'s {_metric_text(metric)} in fiscal {y}?", c, metric, y, fp)
                    for y in ys]
            return Plan("change", subs, "growth", f"{len(ys)} periods")

    if len(qi.companies) >= 2 and qi.relations:
        rel = qi.relations[0]
        subs = [SubQuestion(f"Who are {_name(c)}'s {REL_WORDS.get(rel, rel)}?", c, relation=rel)
                for c in qi.companies]
        return Plan("shared_rel", subs, "intersect", f"relation {rel}")

    sub = SubQuestion(qi.text, qi.companies[0] if qi.companies else None, metric,
                      years[-1] if years else None, fp if metric else None,
                      qi.relations[0] if qi.relations else None)
    return Plan("single", [sub], "none")
