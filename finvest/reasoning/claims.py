"""Financial claim extraction & normalisation.

Turns sentences such as
    "Net income for 2024 was $58.5 billion, up 18% from a year ago."
into normalised tuples  Claim(entity=JPM, metric=net_income, value=5.85e10, unit=USD,
fiscal_year=2024, fiscal_period=FY, scope=total, basis=GAAP, precision=5e7).
Ratios ("CET1 capital ratio was 15.7%") become unit=percent claims; "managed basis"/"adjusted" -> basis non-GAAP,
"average deposits" -> basis average; "JPMorgan Chase Bank, N.A." -> scope subsidiary:<name>.

The tuple representation is what makes contradiction analysis precise: two values are only
comparable if entity, metric, period, scope and basis all match (see contradiction.py).
"""
from __future__ import annotations

import re
from typing import Optional

from ..schema import Claim
from ..text_utils import (FILERS, METRICS, MONEY_RE, entity_kind, find_entities, find_metrics, find_periods,
                          find_segment, parse_money, split_sentences)

PRIOR_RE = re.compile(r"\b(a year ago|year[- ]ago|prior[- ]year|previous year|last year|"
                      r"same (?:quarter|period) (?:a year ago|last year))\b", re.I)
SEQ_RE = re.compile(r"\b(prior quarter|previous quarter|sequential\w*|last quarter)\b", re.I)
NONGAAP_RE = re.compile(r"\b(non[- ]gaap|adjusted|managed basis|fully taxable[- ]equivalent|fte basis|"
                        r"excluding (?:notable|significant) items|underlying)\b", re.I)
AVERAGE_RE = re.compile(r"\baverage\b", re.I)
PCT_RE = re.compile(r"(?P<num>\d{1,3}(?:\.\d+)?)\s?%")
# between a ratio name and its value only linking words are allowed ("CET1 ratio of 15.7%", "ROE was 17%")
PCT_LINK_RE = re.compile(r"^[\s,()a-z.\-]{0,4}(?:\(?[a-z0-9 ,.\-]{0,20}\)?)?\s*(?:was|were|of|at|is|reached|stood at|"
                         r"increased to|decreased to|improved to|declined to|rose to|fell to|:|=)?\s*$", re.I)
QUARTER_WORD = re.compile(r"\b(quarter|quarterly)\b", re.I)
YEAR_WORD = re.compile(r"\b(full[- ]year|fiscal year|annual)\b", re.I)
LOSS_RE = re.compile(r"\b(net loss|operating loss|loss from operations)\b", re.I)


def _prev_quarter(fy: int, fp: str) -> tuple[int, str]:
    q = int(fp[1])
    return (fy, f"Q{q - 1}") if q > 1 else (fy - 1, "Q4")


def extract_claims(text: str, entity: Optional[str], fiscal_year: Optional[int], fiscal_period: Optional[str],
                   chunk_id: Optional[str] = None, doc_id: Optional[str] = None,
                   filing_date: Optional[str] = None) -> list[Claim]:
    claims: list[Claim] = []
    for sent in split_sentences(text):
        if " | " in sent or len(sent) > 600:          # tables: numbers lack scale -> rely on XBRL facts
            continue
        metrics = find_metrics(sent)
        if not metrics:
            continue
        periods = find_periods(sent)
        is_nongaap = bool(NONGAAP_RE.search(sent))
        for m in MONEY_RE.finditer(sent):
            # nearest metric phrase BEFORE the amount, within 120 characters
            before = [x for x in metrics if x[2] <= m.start() and m.start() - x[2] <= 120]
            if not before:
                continue
            metric, ms, me = before[-1]
            value, prec = parse_money(m)
            unit = METRICS[metric]["unit"]
            if unit == "USD" and not m.group("scale") and value < 1e5:
                continue                                   # "$5" without scale: not a financial total
            if unit == "USD/share" and m.group("scale"):
                continue
            if LOSS_RE.search(sent[ms:me + 5]):
                value = -value

            # ---------------- period resolution
            fy, fp = fiscal_year, fiscal_period
            prior = [p for p in periods if p[3] <= m.start()]
            if prior:
                fy, fp = prior[-1][0], prior[-1][1]
                if fp == "FY" and QUARTER_WORD.search(sent[max(0, prior[-1][2] - 40):prior[-1][2]]):
                    fp = fiscal_period if (fiscal_period or "").startswith("Q") else fp
            elif fy is not None:
                window = sent[max(0, ms - 60):m.start()]
                if YEAR_WORD.search(window):
                    fp = "FY"
                elif QUARTER_WORD.search(window) and fp == "FY":
                    fp = None                             # quarter mentioned in an annual doc: unknown which
            # "... $22.7 billion in fiscal 2023" : a period right after the amount wins
            nxt = [p for p in periods if 0 <= p[2] - m.end() <= 25
                   and re.fullmatch(r"\W*(?:in|for|during)?\s*(?:the\s+)?", sent[m.end():p[2]], re.I)]
            after = sent[m.end():m.end() + 45]
            pm = PRIOR_RE.search(after)
            between = after[:pm.start()] if pm else ""
            # "$6.1 billion a year ago" -> prior year;  "up 126% from a year ago" -> NOT prior
            is_prior = pm is not None and not MONEY_RE.search(between) and not re.search(
                r"%|\bup\b|\bdown\b|increas|decreas|declin|grew|rose|fell", between, re.I)
            if nxt:
                fy, fp = nxt[0][0], nxt[0][1]
            elif fy is not None and is_prior:
                fy = fy - 1
            elif fy is not None and fp and fp.startswith("Q") and SEQ_RE.search(after) and \
                    not re.search(r"%|\bup\b|\bdown\b", after[:SEQ_RE.search(after).start()]):
                fy, fp = _prev_quarter(fy, fp)

            ent, scope, basis = _scope_entity_basis(sent, ms, me, entity, is_nongaap)
            if ent is None:
                continue
            claims.append(Claim(entity=ent, metric=metric, value=value, unit=unit, fiscal_year=fy,
                                fiscal_period=fp, scope=scope, basis=basis,
                                source_chunk=chunk_id, source_doc=doc_id, filing_date=filing_date,
                                sentence=sent[:400], precision=prec, origin="text"))

        # ---------------- ratio claims ("CET1 capital ratio of 15.7%", "ROTCE was 22%")
        for metric, ms, me in metrics:
            if METRICS[metric]["unit"] != "percent":
                continue
            pm = PCT_RE.search(sent, me, min(len(sent), me + 45))
            if not pm or not PCT_LINK_RE.match(sent[me:pm.start()]):
                continue
            num = pm.group("num")
            value = float(num)
            prec = 0.5 * 10 ** -(len(num.split(".")[1]) if "." in num else 0)
            fy, fp = fiscal_year, fiscal_period
            prior = [p for p in periods if p[3] <= ms]
            if prior:
                fy, fp = prior[-1][0], prior[-1][1]
            ent, scope, basis = _scope_entity_basis(sent, ms, me, entity, is_nongaap)
            if ent is None:
                continue
            claims.append(Claim(entity=ent, metric=metric, value=value, unit="percent", fiscal_year=fy,
                                fiscal_period=fp, scope=scope, basis=basis, source_chunk=chunk_id, source_doc=doc_id,
                                filing_date=filing_date, sentence=sent[:400], precision=prec, origin="text"))
    return claims


def _scope_entity_basis(sent: str, ms: int, me: int, entity: Optional[str], is_nongaap: bool):
    """Scope = segment / portfolio / legal-entity qualifier; basis = GAAP | non-GAAP | average (+ combos)."""
    clause_start = max(sent.rfind(",", 0, ms), sent.rfind(";", 0, ms), 0)
    clause = sent[clause_start:me + 1]
    seg = find_segment(clause)
    scope = f"segment:{seg}" if seg else "total"
    ent = entity
    for e, _, _ in find_entities(sent[:me]):
        kind = entity_kind(e)
        if kind == "filer":
            ent, scope = e, (scope if seg else "total")
        elif kind == "subsidiary" and e != "Chase":
            scope = f"subsidiary:{e}"            # e.g. JPMorgan Chase Bank, N.A. vs JPMorgan Chase & Co.
    basis = "non-GAAP" if is_nongaap else "GAAP"
    if AVERAGE_RE.search(clause):
        basis = "average" if basis == "GAAP" else f"{basis}, average"
    return ent, scope, basis


def fact_to_claim(f: dict) -> Claim:
    return Claim(entity=f["entity"], metric=f["metric"], value=f["value"], unit=f["unit"],
                 fiscal_year=f["fiscal_year"], fiscal_period=f["fiscal_period"], scope="total", basis="GAAP",
                 source_chunk=None, source_doc=f"XBRL:{f['accn']}", filing_date=f["filed"],
                 sentence=f"{f['concept']} = {f['value']:,.0f} {f['unit']} ({f['form']} filed {f['filed']})",
                 precision=0.5, origin="xbrl")
