"""Common data structures shared by every module."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class Document:
    doc_id: str                       # stable id, e.g. "JPM_10-K_000001961725000270"
    text: str
    source_type: str                  # html | pdf | json | txt
    title: str = ""
    company: Optional[str] = None     # ticker
    form: Optional[str] = None        # 10-K, 10-Q, 8-K, XBRL, REPORT, UPLOAD
    doc_type: Optional[str] = None    # predicted/known class (see processing/classify.py)
    fiscal_year: Optional[int] = None
    fiscal_period: Optional[str] = None   # FY, Q1..Q4
    period_end: Optional[str] = None      # ISO date
    filing_date: Optional[str] = None
    accession: Optional[str] = None
    url: Optional[str] = None
    path: Optional[str] = None
    sha256: Optional[str] = None
    near_duplicate_of: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    chunk_id: str                     # f"{doc_id}::{n}"
    doc_id: str
    text: str
    position: int
    section: str = ""
    company: Optional[str] = None
    fiscal_year: Optional[int] = None
    fiscal_period: Optional[str] = None
    form: Optional[str] = None
    doc_type: Optional[str] = None
    filing_date: Optional[str] = None


@dataclass
class Claim:
    """A normalised factual statement (entity, metric, period, scope, value)."""

    entity: str                       # ticker
    metric: str                       # canonical metric name (revenue, net_income, ...)
    value: float                      # in base unit (USD, shares, ratio)
    unit: str                         # USD | USD/share | percent | count
    fiscal_year: Optional[int]
    fiscal_period: Optional[str]      # FY | Q1..Q4
    scope: str = "total"              # total | segment:<name> | geography:<name>
    basis: str = "GAAP"               # GAAP | non-GAAP
    source_chunk: Optional[str] = None
    source_doc: Optional[str] = None
    filing_date: Optional[str] = None
    sentence: str = ""
    precision: float = 0.0            # absolute rounding precision of the reported value
    origin: str = "text"              # text | xbrl

    def key(self) -> tuple:
        return (self.entity, self.metric, self.fiscal_year, self.fiscal_period, self.scope, self.basis)

    def short(self) -> str:
        from .text_utils import fmt_value, metric_label

        p = (f"FY{self.fiscal_year}" if self.fiscal_period in (None, "FY") else f"{self.fiscal_period} FY{self.fiscal_year}") \
            if self.fiscal_year else "period unknown"
        sc = "" if self.scope == "total" else f" [{self.scope}]"
        b = "" if self.basis == "GAAP" else f" ({self.basis})"
        return f"{self.entity} {metric_label(self.metric)}{sc}{b} {p}: {fmt_value(self.value, self.unit)}"


@dataclass
class Hit:
    chunk_id: str
    score: float
    retriever: str
    rank: int = 0
    text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
