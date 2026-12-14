"""Exact + near-duplicate detection, implemented from scratch.

Exact duplicates: SHA-256 of normalised text.
Near duplicates: MinHash signatures over word 5-shingles + LSH banding.

Maths (for the report):
  Jaccard J(A,B) = |A∩B| / |A∪B|.  For a random hash h, P[min h(A) = min h(B)] = J(A,B),
  so the fraction of equal signature positions over n hash functions is an unbiased estimate of J.
  LSH: split the n=b*r signature into b bands of r rows. Two documents become candidates if any
  band is identical, with probability 1 - (1 - J^r)^b  (S-curve, threshold ≈ (1/b)^(1/r)).
  Candidates are then confirmed with the full signature estimate >= threshold.
"""
from __future__ import annotations

import zlib
from collections import defaultdict

import numpy as np

from ..text_utils import tokenize

_P = np.uint64(4294967311)  # prime > 2^32


class MinHashLSH:
    def __init__(self, num_perm: int = 128, bands: int = 32, shingle_size: int = 5, seed: int = 42):
        assert num_perm % bands == 0, "num_perm must be divisible by bands"
        rng = np.random.default_rng(seed)
        self.num_perm, self.bands, self.rows, self.k = num_perm, bands, num_perm // bands, shingle_size
        self.a = rng.integers(1, 2 ** 32 - 1, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, 2 ** 32 - 1, size=num_perm, dtype=np.uint64)
        self.buckets: list[dict[bytes, list[str]]] = [defaultdict(list) for _ in range(bands)]
        self.sigs: dict[str, np.ndarray] = {}

    @property
    def threshold(self) -> float:
        return (1 / self.bands) ** (1 / self.rows)

    def shingles(self, text: str) -> np.ndarray:
        toks = tokenize(text, keep_stopwords=True)
        if len(toks) < self.k:
            toks = toks + [""] * (self.k - len(toks))
        sh = {" ".join(toks[i:i + self.k]) for i in range(len(toks) - self.k + 1)}
        return np.fromiter((zlib.crc32(s.encode()) for s in sh), dtype=np.uint64, count=len(sh))

    def signature(self, text: str) -> np.ndarray:
        x = self.shingles(text)                                   # (S,) values < 2^32
        sig = np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        for i in range(0, len(x), 20000):                        # blocks bound memory for 300-page 10-Ks
            # (a*x + b) mod p with a, x < 2^32  ->  a*x < 2^64 fits in uint64
            h = (np.outer(self.a, x[i:i + 20000]) % _P + self.b[:, None]) % _P
            sig = np.minimum(sig, h.min(axis=1))
        return sig

    @staticmethod
    def jaccard(s1: np.ndarray, s2: np.ndarray) -> float:
        return float(np.mean(s1 == s2))

    def _band_keys(self, sig: np.ndarray) -> list[bytes]:
        return [sig[i * self.rows:(i + 1) * self.rows].tobytes() for i in range(self.bands)]

    def query(self, sig: np.ndarray) -> list[tuple[str, float]]:
        cands = set()
        for i, key in enumerate(self._band_keys(sig)):
            cands.update(self.buckets[i].get(key, []))
        return sorted(((c, self.jaccard(sig, self.sigs[c])) for c in cands), key=lambda x: -x[1])

    def insert(self, doc_id: str, sig: np.ndarray) -> None:
        self.sigs[doc_id] = sig
        for i, key in enumerate(self._band_keys(sig)):
            self.buckets[i][key].append(doc_id)

    def to_bytes(self, sig: np.ndarray) -> bytes:
        return sig.astype(np.uint64).tobytes()

    def from_bytes(self, blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.uint64)
