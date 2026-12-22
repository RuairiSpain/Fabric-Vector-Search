"""In-memory IVF search over compressed codes (millisecond queries inside a notebook session).

Rows are kept sorted by cluster_id with a CSR offset array, so probing a list is a contiguous
slice and one native call scores all probed lists. Memory = rows x codec bytes (+ rescore copy).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .._native import kernels as K
from .codecs import Codec


class MemoryIVF:
    def __init__(self, centroids: np.ndarray, ids: np.ndarray, labels: np.ndarray, codes: np.ndarray,
                 codec: Codec, rescore: Optional[np.ndarray] = None, rescore_codec: Optional[Codec] = None,
                 metric: str = "cosine", nprobe: int = 8, oversampling: float = 1.0):
        order = np.argsort(np.asarray(labels, np.int64), kind="stable")
        self.labels = np.asarray(labels, np.int64)[order]
        self.ids = np.asarray(ids)[order]
        self.codes = np.ascontiguousarray(np.asarray(codes)[order])
        self.rescore = None if rescore is None else np.ascontiguousarray(np.asarray(rescore)[order])
        self.codec, self.rescore_codec = codec, rescore_codec
        self.centroids = np.ascontiguousarray(centroids, np.float32)
        self.offsets = np.searchsorted(self.labels, np.arange(len(self.centroids) + 1)).astype(np.int64)
        self.metric, self.nprobe, self.oversampling = metric, int(nprobe), float(oversampling)

    @property
    def memory_bytes(self) -> int:
        return int(self.codes.nbytes + (0 if self.rescore is None else self.rescore.nbytes) + self.ids.nbytes)

    def _prep(self, q):
        q = np.asarray(q, np.float32).reshape(-1)
        if self.codec.dim < q.shape[0]:
            q = q[:self.codec.dim]                       # Matryoshka truncation
        return K.l2_normalize(q) if self.metric == "cosine" else q

    def search(self, queries, k: int = 10, nprobe: Optional[int] = None):
        """Returns (scores, ids) arrays of shape (n_queries, k); missing slots are NaN / None."""
        Q = np.atleast_2d(np.asarray(queries, np.float32))
        p = min(int(nprobe or self.nprobe), len(self.centroids))
        out_s = np.full((len(Q), k), np.nan, np.float32)
        out_i = np.full((len(Q), k), None, dtype=object)
        for qi, q in enumerate(Q):
            q = self._prep(q)
            key = self.centroids @ q if self.metric == "cosine" else -((self.centroids - q) ** 2).sum(1)
            probes = np.argsort(-key, kind="stable")[:p]
            ranges = [(int(self.offsets[c]), int(self.offsets[c + 1])) for c in probes
                      if self.offsets[c + 1] > self.offsets[c]]
            if not ranges:
                continue
            rows = np.concatenate([np.arange(s, e) for s, e in ranges])
            if self.metric == "cosine":
                s = self.codec.score(self.codec.prepare_query(q), self.codes, ranges)
            else:
                x = self.codec.decode(self.codes[rows])
                s = -((x - q) ** 2).sum(1)
            m = min(len(s), max(k, int(math.ceil(k * self.oversampling))))
            cand = np.argpartition(-s, m - 1)[:m] if m < len(s) else np.arange(len(s))
            sc = s[cand]
            if self.rescore is not None:
                x = self.rescore_codec.decode(self.rescore[rows[cand]])
                sc = x @ q if self.metric == "cosine" else -((x - q) ** 2).sum(1)
            top = np.argsort(-sc, kind="stable")[:k]
            out_s[qi, :len(top)] = sc[top]
            out_i[qi, :len(top)] = self.ids[rows[cand[top]]]
        return out_s, out_i
