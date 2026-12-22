"""In-memory IVF search, exact search, recall and nprobe auto-tuning.

Used three ways:
  * validation and health checks (estimate recall against exact search on a sample)
  * Lakehouse "in-memory" search mode inside a notebook session
  * the reference behaviour the KQL / Spark search implementations must match
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .trainer import assign, train_centroids


def _topk(scores: np.ndarray, k: int, higher_is_better: bool):
    k = min(k, scores.shape[1])
    key = -scores if higher_is_better else scores
    part = np.argpartition(key, k - 1, axis=1)[:, :k]
    sub = np.take_along_axis(key, part, axis=1)
    order = np.take_along_axis(part, np.argsort(sub, axis=1), axis=1)
    return np.take_along_axis(scores, order, axis=1), order


def exact_search(corpus: np.ndarray, queries: np.ndarray, k: int, metric: str = "cosine",
                 chunk: int = 1024):
    """Brute-force search. Returns (scores, row_indices)."""
    if k < 0 or chunk < 1:
        raise ValueError("k must be non-negative and chunk must be positive")
    if not len(corpus) or not len(queries) or not k:
        shape = (len(queries), min(k, len(corpus)))
        return np.empty(shape, dtype=float), np.empty(shape, dtype=np.int64)
    outs, outi = [], []
    if metric == "euclidean":
        c = np.asarray(corpus, dtype="float64")
        for q in queries:
            diff = c - q
            d2 = np.einsum("ij,ij->i", diff, diff)
            indices = np.argsort(d2, kind="stable")[:k]
            outs.append(d2[indices])
            outi.append(indices)
        return np.vstack(outs), np.vstack(outi)
    for i in range(0, len(queries), chunk):
        q = queries[i:i + chunk]
        s, idx = _topk(q @ corpus.T, k, True)
        outs.append(s); outi.append(idx)
    return np.vstack(outs), np.vstack(outi)


def recall_at_k(approx_ids: np.ndarray, exact_ids: np.ndarray, k: int,
                exclude: Optional[Sequence] = None) -> float:
    """Fraction of the true top-k found in the approximate top-k (averaged over queries).

    exclude: per query, an id to ignore in both lists (the query's own row when the queries
    are drawn from the corpus). Without it every query finds itself, which inflates recall.
    Pass lists searched with k + 1 so k neighbours remain after the exclusion.
    """
    hits = 0
    for i, (a, e) in enumerate(zip(approx_ids, exact_ids)):
        a, e = list(a), list(e)
        if exclude is not None:
            me = exclude[i]
            a = [x for x in a if x != me]
            e = [x for x in e if x != me]
        hits += len(set(a[:k]) & set(e[:k]))
    return hits / float(k * len(exact_ids)) if len(exact_ids) else 1.0


class IVFSearcher:
    """Inverted-file search over NumPy arrays: probe the nprobe nearest lists, scan only them."""

    def __init__(self, centroids: np.ndarray, vectors: np.ndarray, labels: np.ndarray,
                 ids: Optional[Sequence] = None, metric: str = "cosine"):
        self.metric = metric
        self.centroids = np.asarray(centroids, dtype="float32")
        self.vectors = np.asarray(vectors, dtype="float32")
        self.labels = np.asarray(labels, dtype="int64")
        self.ids = np.asarray(ids) if ids is not None else np.arange(len(vectors))
        order = np.argsort(self.labels, kind="stable")
        self._order = order
        self._sorted_labels = self.labels[order]
        nlist = len(self.centroids)
        self._starts = np.searchsorted(self._sorted_labels, np.arange(nlist), side="left")
        self._ends = np.searchsorted(self._sorted_labels, np.arange(nlist), side="right")

    @classmethod
    def build(cls, ids: Sequence, vectors: np.ndarray, metric: str = "cosine", nlist: Optional[int] = None,
              seed: int = 1234) -> "IVFSearcher":
        """Train centroids on prepared vectors (unit length for cosine) and assign every row."""
        from .config import IndexConfig
        x = np.asarray(vectors, dtype="float32")
        k = int(min(nlist or IndexConfig(min_rows_for_index=0).resolve_nlist(len(x)), max(1, len(x) // 39)))
        centroids = train_centroids(x, k, metric, "auto", 5, seed).centroids
        return cls(centroids, x, assign(x, centroids, metric)[1], np.asarray(ids, dtype=object), metric)

    def search_allowed(self, query: np.ndarray, k: int, nprobe: Optional[int] = None,
                       allowed: Optional[np.ndarray] = None):
        """[(id, score)] for one query, best first; equal scores are ordered by id. Higher scores are closer.

        nprobe=None scans every row. allowed is a boolean row mask applied before ranking."""
        q = np.asarray(query, dtype="float64")
        if nprobe is None:
            rows = np.arange(len(self.vectors))
        else:
            _, probes = assign(q[None, :], self.centroids, self.metric,
                               topn=max(1, min(int(nprobe), len(self.centroids))))
            rows = np.concatenate([self._order[self._starts[c]:self._ends[c]] for c in np.ravel(probes)])
        if allowed is not None:
            rows = rows[allowed[rows]]
        v = self.vectors[rows]
        s = v @ q if self.metric == "cosine" else -((v - q) ** 2).sum(1)
        top = np.lexsort((self.ids[rows].astype(str), -s))[:k]
        return [(str(self.ids[r]), float(x)) for r, x in zip(rows[top], s[top])]

    @property
    def list_sizes(self) -> np.ndarray:
        return self._ends - self._starts

    def search(self, queries: np.ndarray, k: int = 10, nprobe: int = 8):
        """Returns (scores, ids, rows_scanned_per_query)."""
        queries = np.atleast_2d(np.asarray(queries, dtype="float32"))
        nprobe = int(min(nprobe, len(self.centroids)))
        _, probes = assign(queries, self.centroids, self.metric, topn=nprobe)
        if probes.ndim == 1:
            probes = probes[:, None]
        hib = self.metric == "cosine"
        fill = -np.inf if hib else np.inf
        out_s = np.full((len(queries), k), fill, dtype="float32")
        out_i = np.full((len(queries), k), -1, dtype=object if self.ids.dtype == object else self.ids.dtype)
        scanned = np.zeros(len(queries), dtype="int64")
        for qi, q in enumerate(queries):
            rows = np.concatenate([self._order[self._starts[p]:self._ends[p]] for p in probes[qi]])
            scanned[qi] = len(rows)
            if len(rows) == 0:
                continue
            v = self.vectors[rows]
            if hib:
                s = v @ q
                top = np.argsort(-s)[:k]
            else:
                s = ((v - q) ** 2).sum(1)
                top = np.argsort(s)[:k]
            out_s[qi, :len(top)] = s[top]
            out_i[qi, :len(top)] = self.ids[rows[top]]
        return out_s, out_i, scanned


def autotune_nprobe(searcher: IVFSearcher, queries: np.ndarray, exact_ids: np.ndarray,
                    k: int = 10, target_recall: float = 0.95, nprobe_max: int = 128,
                    full_curve: bool = False, exclude: Optional[Sequence] = None):
    """Smallest nprobe in 1,2,4,... whose recall@k reaches the target.

    exact_ids must be ids (searcher.ids values) of the true neighbours. With exclude (the
    queries' own ids, when queries come from the corpus) exact_ids must hold k + 1 columns.
    Returns (nprobe, curve) where curve is a list of dicts for reporting.
    """
    curve = []
    chosen = None
    nlist = len(searcher.centroids)
    kk = k + 1 if exclude is not None else k
    cap = min(nprobe_max, nlist)
    if cap < 1:
        raise ValueError("nprobe cap and index list count must be positive")
    p = 1
    while True:
        _, ids, scanned = searcher.search(queries, kk, p)
        r = recall_at_k(ids, exact_ids, k, exclude=exclude)
        curve.append({"nprobe": p, "recall": r, "mean_rows_scanned": float(scanned.mean()),
                      "fraction_scanned": float(scanned.mean() / max(len(searcher.vectors), 1))})
        if r >= target_recall and chosen is None:
            chosen = p
            if not full_curve:
                break
        if p == cap:
            break
        p = min(p * 2, cap)
    if chosen is None:
        chosen = cap
    return chosen, curve
