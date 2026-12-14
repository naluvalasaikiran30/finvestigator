"""Relationship-oriented retrieval over the extracted entity graph.

Nodes = entities (tickers / organisations / people); edges = typed relations with evidence chunk ids.
A query is linked to graph entities via the gazetteer, its relation intent is detected from trigger
words, and the evidence chunks of matching edges are ranked by
    score(chunk) = sum_edges [ 1 + 2·(relation type matches query) + 1·(both endpoints in query) ].
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional

import networkx as nx

from ..text_utils import find_entities

REL_TRIGGERS = {
    "REGULATED_BY": r"regulat|supervis|oversee|oversight|examin|enforcement|consent order|regulator",
    "SUBSIDIARY_OF": r"subsidiar|bank entit|national bank|legal entit|broker-dealer|owns|owned",
    "ACQUIRED": r"acqui|bought|purchase of|merger|takeover",
    "DIVESTED": r"\bsold\b|\bsale of|divest|exit",
    "PARTNERS_WITH": r"partner|collaborat|alliance|co-brand|card program",
    "COMPETES_WITH": r"compet|rival|peer",
    "CUSTOMER_OF": r"\bclient|\bcustomer",
    "EXECUTIVE_OF": r"\bceo\b|\bcfo\b|chief|executive|president|leads?\b|head of|chair",
}


def query_relations(query: str) -> list[str]:
    return [r for r, rx in REL_TRIGGERS.items() if re.search(rx, query, re.I)]


class GraphIndex:
    def __init__(self):
        self.g = nx.MultiDiGraph()

    def add(self, relations: list[dict]) -> None:
        for r in relations:
            self.g.add_edge(r["head"], r["tail"], key=f"{r['rel']}|{r['chunk_id']}", rel=r["rel"],
                            chunk_id=r["chunk_id"], sentence=r.get("sentence", ""))

    def __len__(self) -> int:
        return self.g.number_of_edges()

    def edges_for(self, entity: str, rel: Optional[str] = None) -> list[dict]:
        out = []
        if entity not in self.g:
            return out
        for h, t, d in list(self.g.out_edges(entity, data=True)) + list(self.g.in_edges(entity, data=True)):
            if rel is None or d["rel"] == rel:
                out.append({"head": h, "tail": t, **d})
        return out

    def neighbors(self, entity: str, rel: str, direction: str = "in") -> dict[str, int]:
        """Counts of neighbours with relation rel. direction 'in': X -rel-> entity."""
        counts: dict[str, int] = defaultdict(int)
        if entity not in self.g:
            return counts
        edges = self.g.in_edges(entity, data=True) if direction == "in" else self.g.out_edges(entity, data=True)
        for h, t, d in edges:
            if d["rel"] == rel:
                counts[h if direction == "in" else t] += 1
        return dict(sorted(counts.items(), key=lambda x: -x[1]))

    def search(self, query: str, k: int = 10, allowed: Optional[set[str]] = None) -> list[tuple[str, float]]:
        ents = list(dict.fromkeys(e for e, _, _ in find_entities(query)))
        if not ents:
            return []
        rels = set(query_relations(query))
        scores: dict[str, float] = defaultdict(float)
        for e in ents:
            for ed in self.edges_for(e):
                s = 1.0 + (2.0 if ed["rel"] in rels else 0.0)
                if ed["head"] in ents and ed["tail"] in ents and ed["head"] != ed["tail"]:
                    s += 1.0
                scores[ed["chunk_id"]] += s
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        if allowed is not None:
            ranked = [r for r in ranked if r[0] in allowed]
        return ranked[:k]
