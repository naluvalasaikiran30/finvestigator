"""Self-evaluation of generated answers (no "ask the LLM if it is right").

For every claim in an answer the verifier runs independent checks against the *cited* evidence:
  1. numeric check  - the claimed number must appear in the cited chunk (any unit scale) next to the
                      metric term, or match an XBRL fact for the same entity/metric/period;
  2. NLI check      - for textual statements, max entailment probability over the cited chunk's
                      sentences (cross-encoder) must exceed a threshold; high contradiction => refuted;
  3. coverage check - every sub-question of the plan must have >= 1 supported claim;
  4. decision       - ANSWER / RETRIEVE_MORE (missing coverage, rounds left) / PARTIAL / ABSTAIN.
The verifier is evaluated on its own with labelled supported/unsupported claims
(scripts/eval_verifier.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ..text_utils import METRICS, find_metrics, split_sentences, tokenize, values_match

BARE_NUM_RE = re.compile(r"(?<![\w.])\(?\$?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{2,})\)?(?![\w])")


@dataclass
class Check:
    statement: str
    status: str                     # supported | unsupported | refuted
    method: str                     # numeric | xbrl | nli | extractive
    score: float = 0.0
    evidence: Optional[str] = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Verdict:
    checks: list[Check] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    decision: str = "ANSWER"
    reasons: list[str] = field(default_factory=list)

    @property
    def support_rate(self) -> float:
        return sum(c.status == "supported" for c in self.checks) / max(1, len(self.checks))


def number_in_text(value: float, text: str, metric: Optional[str] = None, rel_tol: float = 0.01) -> bool:
    """Is `value` stated in `text` (allowing $ / thousands / millions / billions presentation)?"""
    from ..text_utils import MONEY_RE, parse_money

    if metric:
        phrases = METRICS.get(metric, {}).get("phrases", [])
        if phrases and not any(p in text.lower() for p in phrases):
            return False
    for m in MONEY_RE.finditer(text):
        v, prec = parse_money(m)
        for s in (1, 1e3, 1e6, 1e9):
            if values_match(abs(value), v * s, rel_tol, prec * s):
                return True
    for m in BARE_NUM_RE.finditer(text):
        try:
            n = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        for s in (1, 1e3, 1e6, 1e9):
            if n and values_match(abs(value), n * s, rel_tol / 5):
                return True
    return False


class Verifier:
    def __init__(self, nli=None, entail_threshold: float = 0.5, rel_tol: float = 0.01):
        self.nli, self.th, self.tol = nli, entail_threshold, rel_tol

    # ------------------------------------------------------------------ atomic checks
    def check_numeric(self, statement: str, value: float, metric: Optional[str], evidence_text: str,
                      xbrl_values: list[float] = ()) -> Check:
        if any(values_match(value, x, self.tol) for x in xbrl_values):
            return Check(statement, "supported", "xbrl", 1.0, "matches XBRL fact")
        if evidence_text and number_in_text(value, evidence_text, metric, self.tol):
            return Check(statement, "supported", "numeric", 1.0, _snippet(evidence_text, metric))
        return Check(statement, "unsupported", "numeric", 0.0, None)

    def check_text(self, statement: str, evidence_text: str) -> Check:
        sents = split_sentences(evidence_text) or [evidence_text]
        if self.nli is None:
            st = set(tokenize(statement))
            best = max(sents, key=lambda s: len(st & set(tokenize(s))))
            ov = len(st & set(tokenize(best))) / max(1, len(st))
            return Check(statement, "supported" if ov >= 0.6 else "unsupported", "lexical", ov, best[:300])
        st = set(tokenize(statement))
        sents = sorted(sents, key=lambda s: -len(st & set(tokenize(s))))[:6]
        window = [" ".join(sents[:i + 1]) for i in range(min(3, len(sents)))]   # also short multi-sentence spans
        cands = sents + window
        probs = self.nli.predict([(s, statement) for s in cands])
        i = max(range(len(cands)), key=lambda j: probs[j]["entailment"])
        ent, con = probs[i]["entailment"], max(p["contradiction"] for p in probs)
        if ent >= self.th:
            return Check(statement, "supported", "nli", ent, cands[i][:300])
        if con >= 0.8:
            return Check(statement, "refuted", "nli", con, None)
        return Check(statement, "unsupported", "nli", ent, cands[i][:300])

    def verify_claim(self, statement: str, evidence_text: str, value: Optional[float] = None,
                     metric: Optional[str] = None, evidence_company: Optional[str] = None,
                     evidence_year: Optional[int] = None, use_numeric: bool = True, use_nli: bool = True) -> Check:
        """Public entry point used for the independent verifier evaluation.

        Combines: entity check (statement company vs evidence company), period check (statement fiscal
        year must be the evidence's period or be mentioned in it), numeric check, then NLI.
        """
        from ..text_utils import companies_in, find_periods

        comps = companies_in(statement)
        if evidence_company and comps and evidence_company not in comps:
            return Check(statement, "unsupported", "entity", 0.0, f"evidence is about {evidence_company}")
        st_years = {fy for fy, _, _, _ in find_periods(statement)}
        ev_years = {fy for fy, _, _, _ in find_periods(evidence_text)} | ({evidence_year} if evidence_year else set())
        if st_years and ev_years and not (st_years & ev_years):
            return Check(statement, "unsupported", "period", 0.0, "statement period not in evidence")
        if value is not None and use_numeric:
            c = self.check_numeric(statement, value, metric, evidence_text)
            if c.status != "supported" or not use_nli or self.nli is None:
                return c
            t = self.check_text(statement, evidence_text)        # numeric found: NLI can still refute
            return t if t.status == "refuted" else c
        if use_nli:
            return self.check_text(statement, evidence_text)
        return Check(statement, "unsupported", "none", 0.0)

    # ------------------------------------------------------------------ decision
    def decide(self, verdict: Verdict, n_subs: int, rounds_left: int, critical_missing: bool) -> Verdict:
        if verdict.missing and rounds_left > 0:
            verdict.decision = "RETRIEVE_MORE"
            verdict.reasons.append(f"{len(verdict.missing)} sub-question(s) lack supported evidence")
        elif verdict.missing and critical_missing:
            verdict.decision = "ABSTAIN"
            verdict.reasons.append("evidence required for the final answer is missing")
        elif verdict.missing:
            verdict.decision = "PARTIAL"
            verdict.reasons.append("some sub-questions unanswered")
        elif any(c.status == "refuted" for c in verdict.checks):
            verdict.decision = "PARTIAL"
            verdict.reasons.append("at least one statement is contradicted by its cited evidence")
        else:
            verdict.decision = "ANSWER"
        return verdict


def _snippet(text: str, metric: Optional[str]) -> str:
    if metric:
        for s in split_sentences(text):
            if find_metrics(s):
                return s[:300]
    return text[:300]
