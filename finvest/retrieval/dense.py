"""Dense (semantic) retrieval: bi-encoder embeddings + FAISS (exact Flat or approximate HNSW).

Embeddings are L2-normalised, so inner product == cosine similarity.
* Flat  : exact brute-force search, O(N·d) per query.
* HNSW  : Hierarchical Navigable Small World graph (Malkov & Yashunin 2018). Each vector is linked to
          M neighbours on several layers; search greedily descends from the sparse top layer,
          keeping a candidate list of size efSearch. ~O(log N) per query, approximate (recall < 1).
Embeddings are cached on disk, so switching Flat <-> HNSW for experiments never re-encodes.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

QUERY_PREFIX = {"bge": "Represent this sentence for searching relevant passages: ", "e5": "query: "}
PASSAGE_PREFIX = {"e5": "passage: "}


def _prefix(model_name: str, table: dict) -> str:
    for key, p in table.items():
        if key in model_name.lower():
            return p
    return ""


class Encoder:
    _cache: dict[tuple, "Encoder"] = {}

    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()

    @classmethod
    def get(cls, model_name: str, device: str = "cpu") -> "Encoder":
        key = (model_name, device)
        if key not in cls._cache:
            cls._cache[key] = cls(model_name, device)
        return cls._cache[key]

    def encode_passages(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        p = _prefix(self.name, PASSAGE_PREFIX)
        return self.model.encode([p + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 500, convert_to_numpy=True).astype("float32")

    def encode_query(self, text: str) -> np.ndarray:
        p = _prefix(self.name, QUERY_PREFIX)
        return self.model.encode([p + text], normalize_embeddings=True, convert_to_numpy=True).astype("float32")


class DenseIndex:
    def __init__(self, encoder: Encoder, index_type: str = "hnsw", hnsw_m: int = 32, ef_search: int = 64):
        self.enc, self.index_type, self.m, self.ef = encoder, index_type, hnsw_m, ef_search
        self.ids: list[str] = []
        self.vecs = np.zeros((0, encoder.dim), dtype="float32")
        self.faiss = None
        self._new_index()

    def _new_index(self) -> None:
        try:
            import faiss
        except ImportError:
            self.faiss = None          # numpy fallback (exact)
            if self.index_type == "hnsw":
                print("[dense] faiss not installed -> exact numpy search")
            return
        d = self.enc.dim
        if self.index_type == "hnsw":
            idx = faiss.IndexHNSWFlat(d, self.m, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = 200
            idx.hnsw.efSearch = self.ef
        else:
            idx = faiss.IndexFlatIP(d)
        self.faiss = idx

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, ids: list[str], texts: list[str], vecs: Optional[np.ndarray] = None) -> float:
        """Encode + add. Returns encoding seconds (for the resource experiments)."""
        existing = set(self.ids)
        keep = [j for j, i in enumerate(ids) if i not in existing]
        new = [(ids[j], texts[j]) for j in keep]
        if not new:
            return 0.0
        t0 = time.perf_counter()
        if vecs is None:
            vecs = self.enc.encode_passages([t for _, t in new])
        else:
            vecs = vecs[keep]
        dt = time.perf_counter() - t0
        self.ids.extend(i for i, _ in new)
        self.vecs = np.vstack([self.vecs, vecs])
        if self.faiss is not None:
            self.faiss.add(vecs)
        return dt

    def search(self, query: str, k: int = 10, allowed: Optional[set[str]] = None) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        q = self.enc.encode_query(query)
        if allowed is not None and len(allowed) < 2000:
            # small filtered subset: exact search over the allowed vectors only
            idxs = [i for i, c in enumerate(self.ids) if c in allowed]
            if not idxs:
                return []
            sims = self.vecs[idxs] @ q[0]
            order = np.argsort(-sims)[:k]
            return [(self.ids[idxs[j]], float(sims[j])) for j in order]
        fetch = min(len(self.ids), k if allowed is None else k * 10)
        if self.faiss is not None:
            scores, idx = self.faiss.search(q, fetch)
            pairs = [(self.ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        else:
            sims = self.vecs @ q[0]
            order = np.argsort(-sims)[:fetch]
            pairs = [(self.ids[i], float(sims[i])) for i in order]
        if allowed is not None:
            pairs = [p for p in pairs if p[0] in allowed]
        return pairs[:k]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vecs)
        (d / "ids.json").write_text(json.dumps({"model": self.enc.name, "ids": self.ids}), encoding="utf-8")

    def load(self, directory: str | Path) -> bool:
        d = Path(directory)
        if not (d / "vectors.npy").exists():
            return False
        meta = json.loads((d / "ids.json").read_text(encoding="utf-8"))
        if meta["model"] != self.enc.name:
            return False
        self.ids, self.vecs = meta["ids"], np.load(d / "vectors.npy")
        self._new_index()
        if self.faiss is not None and len(self.ids):
            self.faiss.add(self.vecs)
        return True
