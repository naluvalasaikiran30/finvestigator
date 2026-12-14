"""Okapi BM25, implemented from scratch with an incremental inverted index.

Score of chunk d for query q:

    BM25(d, q) = sum_{t in q}  IDF(t) * tf(t,d) * (k1 + 1) / ( tf(t,d) + k1 * (1 - b + b * |d| / avgdl) )

    IDF(t) = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )         (Lucene variant, always >= 0)

* tf saturation (k1): the 10th occurrence of "CET1" adds much less than the 1st.
* length normalisation (b): long chunks are not rewarded just for containing more words.
* IDF: rare, specific terms ("CET1", "First Republic", "10-K") dominate common ones ("bank").

Incremental: N, df, |d| and the postings are updated on add(); IDF/avgdl are computed at query time,
so adding documents never requires a rebuild.
"""
from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

from ..text_utils import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)   # term -> {doc_idx: tf}
        self.doc_len: list[int] = []
        self.ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.total_len = 0

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, items: Iterable[tuple[str, str]]) -> None:
        for chunk_id, text in items:
            if chunk_id in self.id_to_idx:
                continue
            idx = len(self.ids)
            toks = tokenize(text)
            for term, tf in Counter(toks).items():
                self.postings[term][idx] = tf
            self.ids.append(chunk_id)
            self.id_to_idx[chunk_id] = idx
            self.doc_len.append(len(toks))
            self.total_len += len(toks)

    def idf(self, term: str) -> float:
        n, df = len(self.ids), len(self.postings.get(term, {}))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10, allowed: Optional[set[str]] = None) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        avgdl = self.total_len / len(self.ids)
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for idx, tf in plist.items():
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / avgdl)
                scores[idx] += idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        out = []
        for idx, s in ranked:
            cid = self.ids[idx]
            if allowed is not None and cid not in allowed:
                continue
            out.append((cid, s))
            if len(out) >= k:
                break
        return out

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"k1": self.k1, "b": self.b, "postings": dict(self.postings), "doc_len": self.doc_len,
                         "ids": self.ids, "total_len": self.total_len}, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls(d["k1"], d["b"])
        obj.postings = defaultdict(dict, d["postings"])
        obj.doc_len, obj.ids, obj.total_len = d["doc_len"], d["ids"], d["total_len"]
        obj.id_to_idx = {c: i for i, c in enumerate(obj.ids)}
        return obj
