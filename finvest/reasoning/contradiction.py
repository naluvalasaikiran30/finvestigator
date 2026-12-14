"""Contradiction & evidence intelligence.

Two numeric claims about "the same thing" only genuinely contradict if ALL of
(entity, metric, fiscal period, scope, basis, unit scale) agree and the values still differ by more
than rounding. Otherwise the difference is explained:

  ENTITY_DIFFERENCE       different company, or parent vs bank subsidiary (e.g. JPMorgan Chase Bank, N.A.)
  PERIOD_DIFFERENCE       different fiscal year or quarter (e.g. FY vs Q4, FY2024 vs FY2023)
  SCOPE_DIFFERENCE        segment vs. company total (e.g. Data Center revenue vs total revenue)
  BASIS_DIFFERENCE        GAAP vs non-GAAP/managed basis, or average vs period-end balance
  SCALE_DIFFERENCE        same digits, different unit scale (thousands vs millions)
  REVISION                later filing reports a different value for the same period (restatement)
  CONTRADICTION           none of the above explains the difference
  CONSISTENT              values agree within reported precision
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import combinations
from typing import Optional

from ..schema import Claim
from ..text_utils import fmt_value, tokenize

GENUINE = {"CONTRADICTION", "REVISION"}


@dataclass
class Conflict:
    a: Claim
    b: Claim
    category: str
    explanation: str

    def to_dict(self) -> dict:
        return {"category": self.category, "explanation": self.explanation,
                "a": {"claim": self.a.short(), "source": self.a.source_chunk or self.a.source_doc,
                      "filed": self.a.filing_date, "sentence": self.a.sentence},
                "b": {"claim": self.b.short(), "source": self.b.source_chunk or self.b.source_doc,
                      "filed": self.b.filing_date, "sentence": self.b.sentence}}


def _days_between(d1: Optional[str], d2: Optional[str]) -> Optional[int]:
    try:
        return abs((date.fromisoformat(d1[:10]) - date.fromisoformat(d2[:10])).days)
    except Exception:
        return None


def _p(c: Claim) -> str:
    return f"FY{c.fiscal_year}" if c.fiscal_period in (None, "FY") else f"{c.fiscal_period} FY{c.fiscal_year}"


def compare_claims(a: Claim, b: Claim, rel_tol: float = 0.01) -> tuple[str, str]:
    if a.entity != b.entity:
        return "ENTITY_DIFFERENCE", f"different entities ({a.entity} vs {b.entity})"
    if (a.fiscal_year, a.fiscal_period) != (b.fiscal_year, b.fiscal_period):
        return "PERIOD_DIFFERENCE", f"different reporting periods ({_p(a)} vs {_p(b)})"
    if a.scope != b.scope:
        if a.scope.startswith("subsidiary:") or b.scope.startswith("subsidiary:"):
            return "ENTITY_DIFFERENCE", (f"different legal entity ({a.scope.replace('subsidiary:', '')} vs "
                                         f"{b.scope.replace('subsidiary:', '')}); parent and bank subsidiary report separately")
        return "SCOPE_DIFFERENCE", f"different scope ({a.scope} vs {b.scope})"
    if a.basis != b.basis:
        if "average" in (a.basis + b.basis):
            return "BASIS_DIFFERENCE", f"average balance vs period-end balance ({a.basis} vs {b.basis})"
        return "BASIS_DIFFERENCE", f"different accounting basis ({a.basis} vs {b.basis})"
    # tolerance = the rounding precision of the less precise value ("$58.5 billion" -> ±$0.05 billion),
    # with a 0.1% floor. Exact XBRL values therefore expose even small restatements.
    tol = max(a.precision, b.precision, 0.001 * max(abs(a.value), abs(b.value)))
    if abs(a.value - b.value) <= tol:
        return "CONSISTENT", "values agree within reported precision"
    if a.value and b.value:
        ratio = max(abs(a.value), abs(b.value)) / min(abs(a.value), abs(b.value))
        for s in (1e3, 1e6, 1e9):
            if abs(ratio / s - 1) < 0.01:
                return "SCALE_DIFFERENCE", f"values differ by a factor of {s:,.0f} (unit scale)"
    gap = _days_between(a.filing_date, b.filing_date)
    if gap is not None and gap > 60:
        newer, older = (a, b) if (a.filing_date or "") > (b.filing_date or "") else (b, a)
        return "REVISION", (f"value revised from {fmt_value(older.value, older.unit)} (filed {older.filing_date}) "
                            f"to {fmt_value(newer.value, newer.unit)} (filed {newer.filing_date}); "
                            f"the later filing supersedes")
    return "CONTRADICTION", (f"{fmt_value(a.value, a.unit)} vs {fmt_value(b.value, b.unit)} for the same entity, "
                             f"metric, period, scope and basis")


def _src(c: Claim) -> str:
    return c.source_doc or c.source_chunk or ""


def analyze_claims(target: Claim | None, claims: list[Claim], rel_tol: float = 0.01,
                   max_period_notes: int = 2) -> tuple[list[Conflict], list[Claim], dict]:
    """Return (conflicts, matching_claims, counts).

    matching_claims are those describing exactly the target (entity, metric, period); they are
    compared pairwise. Claims on the same entity+metric but another period/scope/basis are reported
    as explained differences (not contradictions), capped to keep the output readable.
    """
    conflicts: list[Conflict] = []
    counts: dict[str, int] = {}
    if target is None:
        return conflicts, [], counts
    same_em = [c for c in claims if c.entity == target.entity and c.metric == target.metric]
    match = [c for c in same_em if (c.fiscal_year, c.fiscal_period) == (target.fiscal_year, target.fiscal_period)
             and (target.fiscal_year is not None)]
    others = [c for c in same_em if c not in match and c.fiscal_year is not None]

    seen = set()
    for a, b in combinations(match, 2):
        if _src(a) == _src(b):
            continue
        cat, why = compare_claims(a, b, rel_tol)
        counts[cat] = counts.get(cat, 0) + 1
        key = (cat, round(a.value), round(b.value), a.scope, b.scope, a.basis, b.basis)
        if cat != "CONSISTENT" and key not in seen:
            seen.add(key)
            conflicts.append(Conflict(a, b, cat, why))

    ref = next((m for m in match if m.scope == "total" and m.basis == "GAAP"), match[0] if match else None)
    if ref is not None:
        n, seen_vals = 0, set()
        for c in others:
            if round(c.value, -6) in seen_vals:
                continue
            if n >= max_period_notes:
                break
            cat, why = compare_claims(ref, c, rel_tol)
            if cat == "PERIOD_DIFFERENCE" and c.scope == ref.scope and not _values_close(c, ref, rel_tol):
                seen_vals.add(round(c.value, -6))
                conflicts.append(Conflict(ref, c, cat, why + " - not a contradiction"))
                counts[cat] = counts.get(cat, 0) + 1
                n += 1
    return conflicts, match, counts


def _values_close(a: Claim, b: Claim, tol: float) -> bool:
    return abs(a.value - b.value) <= tol * max(abs(a.value), abs(b.value))


def textual_conflicts(sentences: list[tuple[str, str]], nli, threshold: float = 0.85,
                      max_pairs: int = 15) -> list[dict]:
    """Pairwise NLI over evidence sentences from DIFFERENT documents with topical overlap."""
    if nli is None or len(sentences) < 2:
        return []
    pairs, meta = [], []
    for (s1, d1), (s2, d2) in combinations(sentences, 2):
        if d1 == d2:
            continue
        t1, t2 = set(tokenize(s1)), set(tokenize(s2))
        if len(t1 & t2) / max(1, min(len(t1), len(t2))) < 0.3:
            continue
        pairs.append((s1, s2)); meta.append((d1, d2))
        if len(pairs) >= max_pairs:
            break
    out = []
    for (s1, s2), (d1, d2), p in zip(pairs, meta, nli.predict(pairs) if pairs else []):
        if p["contradiction"] >= threshold:
            out.append({"category": "POSSIBLE_TEXTUAL_CONTRADICTION", "score": round(p["contradiction"], 3),
                        "a": {"sentence": s1, "source": d1}, "b": {"sentence": s2, "source": d2},
                        "explanation": "NLI model predicts contradiction; check periods/scope manually"})
    return out
