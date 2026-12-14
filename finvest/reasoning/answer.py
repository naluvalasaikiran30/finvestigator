"""Answer engine: decompose -> retrieve per sub-question -> extract & select evidence ->
contradiction analysis -> combine -> verify (re-retrieve / abstain) -> structured answer.

Output separates: supported facts (with citations), conflicting evidence, inferences (computed
from facts), missing information, and uncertainty.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from ..retrieval.query_analysis import analyze
from ..schema import Claim, Hit
from ..text_utils import DISPLAY, FILERS, METRICS, fmt_value, metric_label, split_sentences, tokenize
from .contradiction import GENUINE, analyze_claims, textual_conflicts
from .decompose import Plan, SubQuestion, decompose
from .verifier import Check, Verdict, Verifier

REL_DIRECTION = {"REGULATED_BY": "out", "SUBSIDIARY_OF": "in", "ACQUIRED": "out", "DIVESTED": "out",
                 "PARTNERS_WITH": "out", "COMPETES_WITH": "out", "CUSTOMER_OF": "in", "EXECUTIVE_OF": "in"}
REL_PHRASE = {"REGULATED_BY": "is supervised/regulated by", "SUBSIDIARY_OF": "is a subsidiary of",
              "ACQUIRED": "acquired", "DIVESTED": "sold or exited", "PARTNERS_WITH": "partners with",
              "COMPETES_WITH": "competes with", "CUSTOMER_OF": "is a client of", "EXECUTIVE_OF": "is an executive of"}


@dataclass
class SubResult:
    sub: SubQuestion
    hits: list[Hit] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    value: Optional[Claim] = None
    related: dict[str, list[dict]] = field(default_factory=dict)      # relation answers
    sentences: list[dict] = field(default_factory=list)               # extractive answers
    rounds: int = 1
    found: bool = False
    trace: dict = field(default_factory=dict)
    note: str = ""                                                     # why nothing was found (shown to the user)


def _name(t: Optional[str]) -> str:
    return DISPLAY.get(t, t or "?")


def _period(c: Claim) -> str:
    if c.fiscal_period in (None, "FY"):
        return f"fiscal {c.fiscal_year}"
    return f"{c.fiscal_period} of fiscal {c.fiscal_year}"


class AnswerEngine:
    def __init__(self, system):
        self.sys = system
        cfg = system.cfg
        self.cfg = cfg
        self.verifier = Verifier(system.nli, cfg.get_path("reasoning.entail_threshold", 0.5),
                                 cfg.get_path("reasoning.numeric_rel_tolerance", 0.01))

    # ====================================================================== public
    def run(self, query: str, strategy: str = "adaptive", k: Optional[int] = None,
            decomposition: Optional[bool] = None, verify: Optional[bool] = None, use_llm: Optional[bool] = None,
            drop_sub: Optional[int] = None) -> dict:
        t0 = time.perf_counter()
        k = k or self.cfg.get_path("retrieval.k", 10)
        decomposition = self.cfg.get_path("reasoning.decomposition", True) if decomposition is None else decomposition
        verify = self.cfg.get_path("reasoning.verifier", True) if verify is None else verify
        use_llm = self.cfg.get_path("llm.enabled", False) if use_llm is None else use_llm

        qi = analyze(query)
        # A question about the future ("next year", "forecast") gets no default year: filling in the latest
        # reported year would silently answer a different question.
        default_year = None if qi.future else self.sys.latest_year(qi.companies)
        if decomposition:
            plan = decompose(qi, default_year)
        else:
            plan = Plan("single", [SubQuestion(query, qi.companies[0] if qi.companies else None,
                                               qi.metrics[0] if qi.metrics else None,
                                               qi.years[-1] if qi.years else None,
                                               "FY" if qi.metrics else None,
                                               qi.relations[0] if qi.relations else None)], "none")
        if plan.kind == "single" and plan.subs[0].metric and plan.subs[0].fiscal_year is None and qi.latest:
            plan.subs[0].fiscal_year = default_year

        results: list[SubResult] = []
        if qi.future and not qi.years:
            plan.note = "future period: filings report past results; the system does not forecast"
            latest = self._latest_reported_year(qi.companies)
            note = ("The question asks about a future period; filings only report past results and the system does "
                    "not forecast" + (f". The latest reported fiscal year is {latest}" if latest else ""))
            results = [SubResult(sub, note=note, trace={"not_searched": True}) for sub in plan.subs]
            use_llm = False
        for i, sub in enumerate(plan.subs if not results else []):
            if drop_sub is not None and i == drop_sub:
                results.append(SubResult(sub, trace={"dropped": True}))
                continue
            results.append(self._solve(sub, strategy, k, verify))

        out = self._combine(query, plan, results, verify)
        if use_llm and out["decision"] != "ABSTAIN":          # nothing verified to narrate when abstaining
            self._llm_narrative(query, out, results)
        out["timing_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        out["settings"] = {"strategy": strategy, "k": k, "decomposition": decomposition, "verifier": verify,
                           "llm": use_llm}
        return out

    # ====================================================================== solving one sub-question
    def _solve(self, sub: SubQuestion, strategy: str, k: int, verify: bool) -> SubResult:
        rounds = self.cfg.get_path("reasoning.max_retrieval_rounds", 2) if verify else 1
        res = SubResult(sub)
        for r in range(rounds):
            q = sub.text if r == 0 else self._expand(sub)
            kk = k * (2 ** r)
            hits, trace = self.sys.retriever.retrieve(q, strategy if r == 0 else "adaptive", kk)
            res.hits, res.rounds, res.trace = hits, r + 1, trace
            if sub.metric:
                self._numeric(res, verify)
            elif sub.relation and sub.company:
                self._relational(res)
            else:
                self._extractive(res, analyze(sub.text))
            if res.found:
                break
        return res

    def _expand(self, sub: SubQuestion) -> str:
        """Round-2 query reformulation: add metric synonyms, company name variants, period wording."""
        parts = [sub.text]
        if sub.metric in METRICS:
            parts += METRICS[sub.metric]["phrases"][:4]
        if sub.company in FILERS:
            parts += FILERS[sub.company][:2]
        if sub.fiscal_year:
            parts += [f"fiscal year {sub.fiscal_year}", f"FY{sub.fiscal_year}"]
        return " ".join(parts)

    def _numeric(self, res: SubResult, verify: bool) -> None:
        sub = res.sub
        claims = self.sys.store.claims_for_chunks([h.chunk_id for h in res.hits])
        res.claims = claims
        cands = [c for c in claims if c.metric == sub.metric and (sub.company is None or c.entity == sub.company)]
        if sub.fiscal_year is None and cands:
            years = [c.fiscal_year for c in cands if c.fiscal_year]
            sub.fiscal_year = max(years) if years else None
        exact = [c for c in cands if c.fiscal_year == sub.fiscal_year
                 and (c.fiscal_period or "FY") == (sub.fiscal_period or "FY") and c.scope == "total"
                 and c.basis == "GAAP"]
        if exact:
            xb = sorted([c for c in exact if c.origin == "xbrl"], key=lambda c: c.filing_date or "")
            if xb:
                res.value = xb[-1]                                   # latest filing supersedes
            else:
                common = Counter(round(c.value, -5) for c in exact).most_common(1)[0][0]
                res.value = next(c for c in exact if round(c.value, -5) == common)
            res.found = True
        elif not verify and cands:
            # ablation behaviour WITHOUT verification: naive "take the first number for this metric"
            res.value = cands[0]
            res.found = True

    def _relational(self, res: SubResult) -> None:
        sub = res.sub
        direction = REL_DIRECTION.get(sub.relation, "in")
        edges = [e for e in self.sys.graph.edges_for(sub.company, sub.relation)
                 if (e["tail"] if direction == "in" else e["head"]) == sub.company]
        hit_ids = {h.chunk_id for h in res.hits}
        by_other: dict[str, list[dict]] = {}
        for e in edges:
            other = e["head"] if direction == "in" else e["tail"]
            if other == sub.company:
                continue
            e = {**e, "retrieved": e["chunk_id"] in hit_ids}
            by_other.setdefault(other, []).append(e)
        # rank by number of independent evidence chunks, retrieved evidence first
        res.related = dict(sorted(by_other.items(), key=lambda kv: (-sum(x["retrieved"] for x in kv[1]),
                                                                     -len(kv[1])))[:10])
        res.found = bool(res.related)
        if not res.found:
            self._extractive(res, analyze(sub.text))

    def _extractive(self, res: SubResult, qi) -> None:
        # Period check: if the question names a year, a sentence is only usable when its document covers that
        # year or the sentence itself mentions it. Otherwise "loss in 2027" would be answered with 2023 text.
        years = qi.years
        # A year outside the years of the filing text cannot be answered from text: a 2023 sentence like
        # "carryforwards expire in 2027" or "dated January 16, 2018" mentions the year but reports nothing about it.
        lo, hi = self.sys.text_year_range(qi.companies)
        if years and hi and (min(years) > hi or max(years) < lo):
            who = " for " + ", ".join(_name(c) for c in qi.companies) if qi.companies else ""
            span = str(lo) if lo == hi else f"{lo}-{hi}"
            res.note = (f"The filing text in the corpus{who} covers fiscal {span}; "
                        f"there is no filing text for {', '.join(map(str, years))}")
            return
        cand = []
        for h in res.hits[:6]:
            doc_ok = not years or h.meta.get("fiscal_year") in years
            for s in split_sentences(h.text):
                n = len(s.split())
                if 8 <= n <= 90 and " | " not in s and (doc_ok or any(str(y) in s for y in years)):
                    cand.append((s, h))
        if not cand:
            if years and res.hits:
                res.note = (f"No document in the corpus covers {', '.join(map(str, years))}; the retrieved passages "
                            f"are from other years, so they cannot answer the question")
            return
        q = res.sub.text
        enc = getattr(self.sys.dense, "enc", None) if self.sys.dense is not None else None
        if enc is not None:
            import numpy as np

            qv = enc.encode_query(q)[0]
            sv = enc.encode_passages([s for s, _ in cand], batch_size=64)
            scores = sv @ qv
            th = 0.35
        else:
            qt = set(tokenize(q))
            scores = [len(qt & set(tokenize(s))) / max(1, len(qt)) for s, _ in cand]
            th = 0.3
        order = sorted(range(len(cand)), key=lambda i: -float(scores[i]))
        picked, docs = [], Counter()
        for i in order:
            s, h = cand[i]
            if float(scores[i]) < th or docs[h.meta.get("doc_id")] >= 2:
                continue
            picked.append({"sentence": s, "chunk_id": h.chunk_id, "score": round(float(scores[i]), 3)})
            docs[h.meta.get("doc_id")] += 1
            if len(picked) >= 4:
                break
        res.sentences = picked
        res.found = bool(picked)

    # ====================================================================== combination
    def _cite(self, chunk_id: Optional[str]) -> dict:
        if not chunk_id:
            return {}
        ch = self.sys.store.chunk(chunk_id) or {}
        doc = self.sys.store.document(ch.get("doc_id", "")) or {}
        return {"chunk_id": chunk_id, "doc_id": ch.get("doc_id"), "title": doc.get("title"), "url": doc.get("url"),
                "section": ch.get("section"), "filing_date": doc.get("filing_date"), "form": doc.get("form")}

    def _combine(self, query: str, plan: Plan, results: list[SubResult], verify: bool) -> dict:
        facts, inferences, conflicts, missing = [], [], [], []
        verdict = Verdict()

        for r in results:
            s = r.sub
            if r.trace.get("dropped"):
                missing.append(f"[evidence removed for ablation] {s.text}")
                verdict.missing.append(s.text)
                continue
            if s.metric:
                target = Claim(s.company or "", s.metric, 0.0, "", s.fiscal_year, s.fiscal_period or "FY")
                confl, _, _ = analyze_claims(target, r.claims, self.verifier.tol)
                conflicts += [c.to_dict() for c in confl]
                if r.value is None:
                    missing.append(r.note or f"No evidence for {_name(s.company)} {metric_label(s.metric)} in "
                                   f"{'fiscal ' + str(s.fiscal_year) if s.fiscal_year else 'the requested period'}")
                    verdict.missing.append(s.text)
                    continue
                v = r.value
                stmt = f"{_name(v.entity)} {metric_label(v.metric)} for {_period(v)} was {fmt_value(v.value, v.unit)}"
                cite = self._cite(v.source_chunk)
                facts.append({"statement": stmt, "value": v.value, "unit": v.unit, "entity": v.entity,
                              "metric": v.metric, "fiscal_year": v.fiscal_year, "fiscal_period": v.fiscal_period,
                              "origin": v.origin, "citations": [cite] if cite else [],
                              "source_sentence": v.sentence, "sub_question": s.text})
                if verify:
                    ev = (self.sys.store.chunk(v.source_chunk) or {}).get("text", "")
                    xb = [f["value"] for f in self.sys.store.facts(v.entity, v.metric, v.fiscal_year,
                                                                   v.fiscal_period or "FY")]
                    chk = self.verifier.check_numeric(stmt, v.value, v.metric, ev, xb)
                    if s.fiscal_year is not None and v.fiscal_year != s.fiscal_year:
                        chk.status, chk.evidence = "unsupported", "evidence refers to a different period"
                    verdict.checks.append(chk)
                    facts[-1]["verification"] = chk.to_dict()
            elif r.related:
                for other, edges in r.related.items():
                    best = sorted(edges, key=lambda e: -e["retrieved"])[0]
                    h, t = (other, s.company) if REL_DIRECTION.get(s.relation) == "in" else (s.company, other)
                    stmt = f"{_name(h)} {REL_PHRASE.get(s.relation, s.relation)} {_name(t)}"
                    fact = {"statement": stmt, "relation": s.relation, "entity": other, "n_evidence": len(edges),
                            "citations": [self._cite(e["chunk_id"]) for e in edges[:3]],
                            "source_sentence": best["sentence"], "sub_question": s.text}
                    if verify:
                        chk = self.verifier.check_text(stmt, best["sentence"])
                        verdict.checks.append(chk)
                        fact["verification"] = chk.to_dict()
                        if chk.status != "supported":
                            fact["note"] = "relation extracted by rule but not entailed by the evidence sentence"
                    facts.append(fact)
            elif r.sentences:
                for sdict in r.sentences:
                    chk = Check(sdict["sentence"], "supported", "extractive", sdict["score"], sdict["sentence"])
                    if verify:
                        verdict.checks.append(chk)
                    facts.append({"statement": sdict["sentence"], "citations": [self._cite(sdict["chunk_id"])],
                                  "relevance": sdict["score"], "sub_question": s.text,
                                  **({"verification": chk.to_dict()} if verify else {})})
            else:
                missing.append(r.note or f"No sufficiently relevant evidence found for: {s.text}")
                verdict.missing.append(s.text)

        # de-duplicate conflicts found by several sub-questions
        uniq, seen = [], set()
        for c in conflicts:
            key = (c["category"], frozenset([c["a"].get("claim", c["a"].get("sentence")),
                                             c["b"].get("claim", c["b"].get("sentence"))]))
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        conflicts = uniq

        # consistency questions: show the value reported by EACH source instead of one value
        if plan.operation == "conflict_analysis" and facts:
            s0 = plan.subs[0]
            pool = {id(c): c for r in results for c in r.claims}.values()
            per_src: dict[str, Claim] = {}
            for c in pool:
                if (c.entity, c.metric, c.fiscal_year, c.fiscal_period or "FY") == \
                        (s0.company, s0.metric, s0.fiscal_year, s0.fiscal_period or "FY"):
                    per_src.setdefault(f"{c.source_doc}|{c.scope}|{c.basis}", c)
            src_facts = []
            for c in sorted(per_src.values(), key=lambda c: (c.origin, c.filing_date or "")):
                doc = self.sys.store.document(c.source_doc or "") or {}
                src = doc.get("title") or (f"XBRL data (accession {c.source_doc[5:]}, filed {c.filing_date})"
                                           if (c.source_doc or "").startswith("XBRL:") else c.source_doc)
                sc = "" if c.scope == "total" else f" [{c.scope}]"
                b = "" if c.basis == "GAAP" else f" ({c.basis})"
                src_facts.append({"statement": f"{src}: {metric_label(c.metric)}{sc}{b} for {_period(c)} = "
                                               f"{fmt_value(c.value, c.unit)}", "value": c.value, "unit": c.unit,
                                  "entity": c.entity, "metric": c.metric, "fiscal_year": c.fiscal_year,
                                  "fiscal_period": c.fiscal_period, "origin": c.origin, "scope": c.scope,
                                  "basis": c.basis, "citations": [self._cite(c.source_chunk)] if c.source_chunk else [],
                                  "source_sentence": c.sentence, "sub_question": "per-source value",
                                  **({"verification": facts[0].get("verification")} if verify else {})})
            if src_facts:
                facts = src_facts

        # ------------------------------------------------ inferences (computed, explicitly marked)
        num = [f for f in facts if "value" in f and (not verify or f.get("verification", {}).get("status") == "supported")]
        answer_text = ""
        if plan.operation in ("compare", "compare_growth") and num:
            answer_text, infs = self._compare(plan, num)
            inferences += infs
        elif plan.operation == "growth" and len(num) >= 2:
            answer_text, infs = self._growth(num)
            inferences += infs
        elif plan.operation == "intersect":
            sets = [set(r.related) for r in results if r.related]
            if len(sets) == len(results) and sets:
                shared = set.intersection(*sets)
                comps = " and ".join(_name(r.sub.company) for r in results)
                rel_word = {"REGULATED_BY": "regulators", "SUBSIDIARY_OF": "subsidiaries", "CUSTOMER_OF": "clients",
                            "COMPETES_WITH": "competitors", "PARTNERS_WITH": "partners", "ACQUIRED": "acquisitions",
                            "DIVESTED": "divestitures", "EXECUTIVE_OF": "executives"}.get(plan.subs[0].relation,
                                                                                         plan.subs[0].relation)
                answer_text = (f"Shared {rel_word} of {comps}: "
                               f"{', '.join(sorted(shared)) or 'none found in the evidence'}.")
                inferences.append({"statement": answer_text, "derived_from": "intersection of per-company relation sets"})
        elif plan.operation == "conflict_analysis":
            genuine = [c for c in conflicts if c["category"] in GENUINE]
            explained = [c for c in conflicts if c["category"] not in GENUINE]
            if num:
                core = [f for f in num if f.get("scope", "total") == "total" and f.get("basis", "GAAP") == "GAAP"]
                vals = list(dict.fromkeys(fmt_value(f["value"], f["unit"]) for f in core))
                s0 = plan.subs[0]
                head = (f"{len(core)} source(s) report {_name(s0.company)} {metric_label(s0.metric)} for fiscal "
                        f"{s0.fiscal_year} (GAAP, company total): {', '.join(vals)}. ") if core else ""
                answer_text = (head +
                               (f"{len(genuine)} genuine conflict(s)/revision(s) found" if genuine else
                                "No genuine contradiction across the retrieved sources") +
                               (f"; {len(explained)} apparent difference(s) are explained by period/scope/basis."
                                if explained else "."))

        if not answer_text:
            if facts and "value" in facts[0]:
                answer_text = "; ".join(f["statement"] for f in facts) + "."
            elif facts and facts[0].get("relation"):
                answer_text = "; ".join(f["statement"] for f in facts[:6]) + "."
            elif facts:
                answer_text = "Relevant statements from the sources are listed under supported facts."

        # textual contradiction check for descriptive answers
        sent_facts = [(f["statement"], (f["citations"][0] or {}).get("doc_id", "")) for f in facts
                      if "value" not in f and not f.get("relation") and f.get("citations")]
        conflicts += textual_conflicts(sent_facts, self.sys.nli) if verify else []

        # ------------------------------------------------ decision & uncertainty
        critical = plan.operation in ("compare", "compare_growth", "growth", "intersect") or len(plan.subs) == 1
        if verify:
            self.verifier.decide(verdict, len(plan.subs), 0, critical)
        decision = verdict.decision if verify else "ANSWER (unverified)"
        if verify and decision == "ABSTAIN":
            answer_text = ("I cannot answer reliably: " + "; ".join(missing)) if missing else "Insufficient evidence."
        unc = self._uncertainty(facts, conflicts, missing, verdict if verify else None)

        return {
            "query": query, "answer": answer_text, "decision": decision,
            "plan": {"kind": plan.kind, "operation": plan.operation, "note": plan.note,
                     "sub_questions": [{"text": r.sub.text, "company": r.sub.company, "metric": r.sub.metric,
                                        "fiscal_year": r.sub.fiscal_year, "relation": r.sub.relation,
                                        "retrieval_rounds": r.rounds, "found": r.found} for r in results]},
            "supported_facts": facts, "conflicts": conflicts, "inferences": inferences, "missing": missing,
            "uncertainty": unc,
            "verification": {"support_rate": round(verdict.support_rate, 3) if verify else None,
                             "reasons": verdict.reasons, "checks": [c.to_dict() for c in verdict.checks]},
            "evidence": [[{"chunk_id": h.chunk_id, "rank": h.rank, "score": round(h.score, 4), "text": h.text,
                           **h.meta} for h in r.hits] for r in results],
            "trace": [r.trace for r in results],
        }

    def _compare(self, plan: Plan, num: list[dict]) -> tuple[str, list[dict]]:
        infs = []
        years = sorted({f["fiscal_year"] for f in num})
        metric = metric_label(num[0]["metric"])
        if plan.operation == "compare_growth" and len(years) >= 2:
            growth = {}
            for c in dict.fromkeys(f["entity"] for f in num):
                fs = sorted([f for f in num if f["entity"] == c], key=lambda f: f["fiscal_year"])
                if len(fs) >= 2 and fs[0]["value"]:
                    g = (fs[-1]["value"] - fs[0]["value"]) / abs(fs[0]["value"]) * 100
                    growth[c] = g
                    infs.append({"statement": f"{_name(c)} {metric} changed {g:+.1f}% from fiscal "
                                              f"{fs[0]['fiscal_year']} to {fs[-1]['fiscal_year']}",
                                 "derived_from": [fs[0]["statement"], fs[-1]["statement"]]})
            if len(growth) >= 2:
                best = max(growth, key=growth.get)
                return (f"{_name(best)} had the higher {metric} growth ({growth[best]:+.1f}%).", infs)
            return ("Growth could not be compared for all companies.", infs)
        y = years[-1]
        fs = sorted([f for f in num if f["fiscal_year"] == y], key=lambda f: -f["value"])
        if len(fs) >= 2:
            a, b = fs[0], fs[1]
            diff = a["value"] - b["value"]
            ratio = a["value"] / b["value"] if b["value"] else float("nan")
            stmt = (f"{_name(a['entity'])} had higher {metric} than {_name(b['entity'])} in fiscal {y} "
                    f"({fmt_value(a['value'], a['unit'])} vs {fmt_value(b['value'], b['unit'])}; difference "
                    f"{fmt_value(diff, a['unit'])}, {ratio:.2f}x)")
            infs.append({"statement": stmt, "derived_from": [a["statement"], b["statement"]],
                         "caveat": "fiscal years of different companies may end in different months"})
            ranking = " > ".join(_name(f["entity"]) for f in fs)
            return (stmt + (f". Ranking: {ranking}." if len(fs) > 2 else "."), infs)
        return ("Only one company's value was found; comparison not possible.", infs)

    def _growth(self, num: list[dict]) -> tuple[str, list[dict]]:
        fs = sorted(num, key=lambda f: f["fiscal_year"])
        infs = []
        for a, b in zip(fs, fs[1:]):
            if a["value"]:
                g = (b["value"] - a["value"]) / abs(a["value"]) * 100
                infs.append({"statement": f"{_name(b['entity'])} {metric_label(b['metric'])} changed {g:+.1f}% "
                                          f"from fiscal {a['fiscal_year']} to {b['fiscal_year']} "
                                          f"({fmt_value(a['value'], a['unit'])} -> {fmt_value(b['value'], b['unit'])})",
                             "derived_from": [a["statement"], b["statement"]]})
        return ("; ".join(i["statement"] for i in infs) + "." if infs else "", infs)

    def _uncertainty(self, facts, conflicts, missing, verdict) -> dict:
        score, reasons = 0, []
        cats = Counter(c["category"] for c in conflicts)
        if cats.get("CONTRADICTION"):
            score += 2; reasons.append(f"{cats['CONTRADICTION']} unexplained contradiction(s) in sources")
        if cats.get("REVISION"):
            score += 1; reasons.append("a reported value was later revised")
        if cats.get("POSSIBLE_TEXTUAL_CONTRADICTION"):
            score += 1; reasons.append("possible textual contradiction between sources")
        if missing:
            score += 2; reasons.append(f"{len(missing)} piece(s) of information missing")
        if any(f.get("origin") == "text" for f in facts):
            score += 1; reasons.append("some figures come from narrative text only (no XBRL confirmation)")
        if verdict is None:
            score += 1; reasons.append("verification disabled")
        elif verdict.checks and verdict.support_rate < 1:
            score += 1; reasons.append(f"only {verdict.support_rate:.0%} of statements verified")
        if facts and all("relevance" in f for f in facts) and max(f["relevance"] for f in facts) < 0.5:
            score += 1; reasons.append("low semantic similarity between question and evidence")
        level = "low" if score == 0 else "medium" if score <= 2 else "high"
        return {"level": level, "score": score, "reasons": reasons}

    # ====================================================================== optional LLM narrative
    def _latest_reported_year(self, companies: list[str]) -> Optional[int]:
        """Latest fiscal year with annual XBRL figures for the given banks (all banks if none named)."""
        sql = "SELECT MAX(fiscal_year) m FROM facts WHERE fiscal_period='FY'"
        params: tuple = ()
        if companies:
            sql += f" AND entity IN ({','.join('?' * len(companies))})"
            params = tuple(companies)
        r = self.sys.store.q(sql, params)
        return r[0]["m"] if r and r[0]["m"] else None

    def _llm_narrative(self, query: str, out: dict, results: list[SubResult]) -> None:
        from . import llm

        evidence = [(h.chunk_id, h.text) for r in results for h in r.hits[:3]]
        try:
            gen = llm.generate(self.cfg, query, [f["statement"] for f in out["supported_facts"]], evidence)
        except Exception as e:
            out["llm"] = {"error": str(e)}
            return
        ev_text = "\n".join(t for _, t in evidence) + "\n" + "\n".join(f["statement"] for f in out["supported_facts"])
        checks = []
        for s in split_sentences(gen["text"]):
            nums = re.findall(r"\$?\d[\d,.]*\s*(?:billion|million)?", s)
            from ..text_utils import MONEY_RE, parse_money

            m = MONEY_RE.search(s)
            if m:
                chk = self.verifier.check_numeric(s, parse_money(m)[0], None, ev_text)
            else:
                chk = self.verifier.check_text(s, ev_text[:6000]) if nums or len(s.split()) > 4 else None
            if chk:
                checks.append(chk.to_dict())
        gen["sentence_checks"] = checks
        gen["unsupported_sentences"] = [c["statement"] for c in checks if c["status"] != "supported"]
        out["llm"] = gen
