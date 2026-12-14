"""Adaptive retrieval: query analysis -> intent distribution -> retriever weights -> weighted RRF.

Retrievers
  bm25        lexical, from scratch (exact terminology, product codes, numbers)
  dense       semantic bi-encoder + FAISS (paraphrases, conceptual questions)
  graph       relationship edges with evidence chunks (who supplies / acquired / competes)
  structured  XBRL fact sheets filtered by company & fiscal year (numeric look-ups)

Fusion: weighted Reciprocal Rank Fusion
    RRF(c) = sum_r  w_r / (k_rrf + rank_r(c))
RRF uses ranks, not raw scores, so BM25 scores (unbounded) and cosine similarities ([-1,1]) can be
combined without calibration. Weights w_r come from the intent distribution:
    w = sum_i p(intent_i | q) · W[intent_i]
Temporal and company constraints become metadata filters (with an unfiltered fallback when they
would leave fewer than k candidates).
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Callable, Optional

from ..schema import Hit
from .query_analysis import INTENTS, QueryInfo, analyze, rule_intent_scores

RETRIEVERS = ["bm25", "dense", "graph", "structured"]
#                   bm25  dense graph struct
INTENT_WEIGHTS = {
    "exact_lookup":  [0.45, 0.20, 0.05, 0.30],
    "semantic":      [0.25, 0.65, 0.10, 0.00],
    "temporal":      [0.30, 0.30, 0.05, 0.35],
    "relational":    [0.20, 0.25, 0.55, 0.00],
    "comparative":   [0.35, 0.25, 0.05, 0.35],
    "contradiction": [0.40, 0.40, 0.05, 0.15],
}
STRATEGIES = ["bm25", "dense", "graph", "structured", "hybrid", "adaptive"]


class HybridRetriever:
    def __init__(self, store, bm25, dense, graph, intent_fn: Optional[Callable[[str], dict]] = None,
                 rrf_k: int = 60):
        self.store, self.bm25, self.dense, self.graph = store, bm25, dense, graph
        self.intent_fn = intent_fn
        self.rrf_k = rrf_k
        self.meta: dict[str, tuple] = {}
        self.refresh_meta()

    def refresh_meta(self) -> None:
        self.meta = {r["chunk_id"]: (r["company"], r["fiscal_year"], r["form"], r["fiscal_period"])
                     for r in self.store.q("SELECT chunk_id, company, fiscal_year, form, fiscal_period FROM chunks")}

    # ---------------------------------------------------------------- helpers
    def intents(self, query: str, qi: QueryInfo) -> dict[str, float]:
        if self.intent_fn is not None:
            try:
                return self.intent_fn(query)
            except Exception as e:  # pragma: no cover
                print(f"[router] intent model failed ({e}); using rules")
        return rule_intent_scores(qi)

    def allowed(self, qi: QueryInfo, companies: bool = True, years: bool = True) -> Optional[set[str]]:
        comp = set(qi.companies) if companies and qi.companies else None
        yrs = set(qi.years) if years and qi.years else None
        if comp is None and yrs is None:
            return None
        out = set()
        for cid, (c, fy, _, _) in self.meta.items():
            if comp is not None and c is not None and c not in comp:
                continue
            if yrs is not None and fy is not None and fy not in yrs:
                continue
            out.add(cid)
        return out

    def _structured(self, query: str, qi: QueryInfo, k: int, allowed: Optional[set[str]]) -> list[tuple[str, float]]:
        cands = {cid for cid, (c, fy, form, _) in self.meta.items() if form == "XBRL"
                 and (not qi.companies or c in qi.companies) and (not qi.years or fy in qi.years)}
        if allowed is not None:
            cands &= allowed
        if not cands:
            return []
        return self.bm25.search(query, k, allowed=cands)

    def run_single(self, name: str, query: str, k: int, qi: QueryInfo,
                   allowed: Optional[set[str]] = None) -> list[tuple[str, float]]:
        if name == "bm25":
            return self.bm25.search(query, k, allowed)
        if name == "dense":
            return self.dense.search(query, k, allowed) if self.dense is not None else []
        if name == "graph":
            return self.graph.search(query, k, allowed)
        if name == "structured":
            return self._structured(query, qi, k, allowed)
        raise ValueError(name)

    def _rrf(self, ranked: dict[str, list[tuple[str, float]]], weights: dict[str, float]) -> list[tuple[str, float]]:
        fused: dict[str, float] = defaultdict(float)
        for name, lst in ranked.items():
            w = weights.get(name, 0.0)
            for rank, (cid, _) in enumerate(lst, 1):
                fused[cid] += w / (self.rrf_k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])

    # ---------------------------------------------------------------- main API
    def retrieve(self, query: str, strategy: str = "adaptive", k: int = 10, use_filters: bool = True,
                 qi: Optional[QueryInfo] = None) -> tuple[list[Hit], dict]:
        qi = qi or analyze(query)
        trace: dict = {"strategy": strategy, "query": query}
        t0 = time.perf_counter()
        if strategy in ("bm25", "dense", "graph", "structured"):
            res = self.run_single(strategy, query, k, qi)
            trace["timing_ms"] = {strategy: 1000 * (time.perf_counter() - t0)}
            return self._hits(res, strategy), trace

        depth = max(k * 3, 30)
        if strategy == "hybrid":
            weights = {"bm25": 1.0, "dense": 1.0, "graph": 1.0, "structured": 0.0}
            allowed = None
        else:  # adaptive
            p = self.intents(query, qi)
            vec = [sum(p.get(i, 0) * INTENT_WEIGHTS[i][j] for i in INTENTS) for j in range(len(RETRIEVERS))]
            weights = dict(zip(RETRIEVERS, vec))
            if qi.quoted or qi.codes:
                weights["bm25"] += 0.15
            if not (qi.companies or qi.orgs):
                weights["graph"] = 0.0
            if not qi.metrics:
                weights["structured"] *= 0.3
            allowed = self.allowed(qi) if use_filters else None
            trace["intents"] = {i: round(v, 3) for i, v in sorted(p.items(), key=lambda x: -x[1])}
            trace["filters"] = {"companies": qi.companies, "years": qi.years,
                                "n_allowed": None if allowed is None else len(allowed)}
        trace["weights"] = {r: round(w, 3) for r, w in weights.items()}

        ranked, timing = {}, {}
        for name, w in weights.items():
            if w <= 0:
                continue
            t1 = time.perf_counter()
            ranked[name] = self.run_single(name, query, depth, qi, allowed)
            if allowed is not None and len(ranked[name]) < k and name in ("bm25", "dense"):
                extra = self.run_single(name, query, depth, qi, None)     # unfiltered fallback
                seen = {c for c, _ in ranked[name]}
                ranked[name] += [x for x in extra if x[0] not in seen]
            timing[name] = round(1000 * (time.perf_counter() - t1), 1)
        fused = self._rrf(ranked, weights)[:k]
        trace["per_retriever_top"] = {n: [c for c, _ in lst[:5]] for n, lst in ranked.items()}
        trace["timing_ms"] = timing
        return self._hits(fused, strategy), trace

    def _hits(self, pairs: list[tuple[str, float]], retriever: str) -> list[Hit]:
        rows = self.store.chunks([c for c, _ in pairs])
        hits = []
        for rank, (cid, s) in enumerate(pairs, 1):
            r = rows.get(cid)
            if r is None:
                continue
            hits.append(Hit(chunk_id=cid, score=float(s), retriever=retriever, rank=rank, text=r["text"],
                            meta={k: r[k] for k in ("doc_id", "company", "fiscal_year", "fiscal_period", "form",
                                                    "section", "filing_date")}))
        return hits
