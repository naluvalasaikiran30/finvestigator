"""Evaluation metrics: retrieval (Recall@k, MRR, nDCG@k, evidence coverage) and answer quality."""
from __future__ import annotations

import math
import re
from typing import Optional

from .reasoning.contradiction import GENUINE
from .text_utils import DISPLAY, canonical_entity


# --------------------------------------------------------------------------- relevance
def chunk_matches(spec: dict, row: dict) -> bool:
    if spec.get("company") and row.get("company") != spec["company"]:
        return False
    if spec.get("form") and row.get("form") != spec["form"]:
        return False
    if spec.get("fiscal_year") and row.get("fiscal_year") != spec["fiscal_year"]:
        return False
    text = " ".join((row.get("text") or "").lower().split())
    return any(" ".join(s.lower().split()) in text for s in spec.get("contains", []))


def retrieval_metrics(rows: list[dict], specs: list[dict], k: int) -> dict:
    rel = [any(chunk_matches(s, r) for s in specs) for r in rows[:k]]
    covered = [any(chunk_matches(s, r) for r in rows[:k]) for s in specs]
    first = next((i + 1 for i, x in enumerate(rel) if x), None)
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(rel) if x)
    n_rel = min(k, max(1, sum(rel)))            # ideal: all top positions relevant (binary, unknown pool size)
    idcg = sum(1 / math.log2(i + 2) for i in range(n_rel))
    return {"hit": float(any(rel)), "mrr": 1 / first if first else 0.0, "ndcg": dcg / idcg if idcg else 0.0,
            "evidence_recall": sum(covered) / len(covered) if covered else 0.0,
            "all_evidence": float(all(covered)) if covered else 0.0}


# --------------------------------------------------------------------------- answers
PCT_RE = re.compile(r"changed ([+-]?\d+(?:\.\d+)?)%")


def _abstained(out: dict) -> bool:
    return out["decision"] in ("ABSTAIN",) or not out["supported_facts"]


def score_answer(q: dict, out: dict) -> dict:
    t = q["answer_type"]
    abst = _abstained(out)
    res = {"abstained": abst, "correct": False, "detail": ""}
    facts = out.get("supported_facts", [])
    if t == "abstain":
        res["correct"] = abst or out["decision"] == "PARTIAL"
        return res
    if abst:
        res["detail"] = "abstained on answerable query"
        return res
    if t == "number":
        cand = [f for f in facts if "value" in f and f.get("entity") == q.get("company")
                and f.get("metric") == q.get("metric")] or [f for f in facts if "value" in f]
        if cand:
            v, ref = cand[0]["value"], q["reference_value"]
            res["correct"] = abs(v - ref) <= q.get("tolerance", 0.01) * abs(ref)
            res["detail"] = f"got {v:,.2f} expected {ref:,.2f}"
    elif t == "percent":
        texts = " ".join(i["statement"] for i in out.get("inferences", [])) + " " + out.get("answer", "")
        m = PCT_RE.findall(texts)
        if m:
            g = float(m[-1])
            res["correct"] = abs(g - q["reference_value"]) <= q.get("tolerance_abs", 1.0)
            res["detail"] = f"got {g:+.1f}% expected {q['reference_value']:+.1f}%"
    elif t == "entity":
        ans = out.get("answer", "")
        pos = {c: ans.find(DISPLAY.get(c, c)) for c in DISPLAY if DISPLAY.get(c, c) in ans}
        first = min(pos, key=pos.get) if pos else None
        res["correct"] = first == q["reference_entity"]
        res["detail"] = f"first entity in answer: {first}"
    elif t == "list":
        got = {canonical_entity(f.get("entity", "")).lower() for f in facts if f.get("relation")}
        got |= {canonical_entity(w).lower() for f in facts for w in re.findall(r"[A-Z][\w\-]+(?: [A-Z][\w\-]+)?", f["statement"])}
        ref = {canonical_entity(x).lower() for x in q["reference_list"]}
        hit = len(ref & got)
        res["recall"] = hit / len(ref)
        res["correct"] = res["recall"] >= 0.5
        res["detail"] = f"found {sorted(ref & got)} of {sorted(ref)}"
    elif t == "keywords":
        text = " ".join(f["statement"] for f in facts).lower()
        found = [kw for kw in q["reference_keywords"] if kw.lower() in text]
        res["recall"] = len(found) / len(q["reference_keywords"])
        res["correct"] = res["recall"] >= 2 / 3
        res["detail"] = f"keywords found {found}"
    elif t == "consistency":
        cats = {c["category"] for c in out.get("conflicts", [])}
        if q["reference_label"] == "consistent":
            res["correct"] = not (cats & GENUINE)
        else:
            res["correct"] = bool(cats & set(q.get("expected_categories", [])))
        res["detail"] = f"conflict categories {sorted(cats)}"
    return res


def citation_precision(q: dict, out: dict, store) -> Optional[float]:
    specs = q.get("evidence") or []
    cites = [c for f in out.get("supported_facts", []) for c in f.get("citations", []) if c.get("chunk_id")]
    if not specs or not cites:
        return None
    rows = store.chunks([c["chunk_id"] for c in cites])
    ok = sum(any(chunk_matches(s, rows[c["chunk_id"]]) for s in specs) for c in cites if c["chunk_id"] in rows)
    return ok / len(cites)
