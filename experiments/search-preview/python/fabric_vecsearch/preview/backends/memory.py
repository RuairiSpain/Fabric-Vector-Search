"""In-memory backend: the whole index (vectors, lists, metadata, BM25 postings) in the notebook.

Use it for millisecond queries on up to a few million rows (memory ~ rows x dim x 4 bytes
plus metadata), for tests, and as the reference behaviour of the Spark and KQL backends.
Build it from a pandas frame, or load the active Lakehouse / Eventhouse index with
`MemoryBackend.from_store(...)`.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from fabric_vecindex.config import IndexConfig
from fabric_vecindex.trainer import assign, train_centroids
from fabric_vecindex.vectors import l2_normalize, prepare_vectors

from ..filters import Expr, to_pandas_mask
from ..text import BM25Index, BM25Params
from .base import SearchBackend


class MemoryBackend(SearchBackend):
    def __init__(self, ids: Sequence, vectors: np.ndarray, metadata: Optional[pd.DataFrame] = None,
                 centroids: Optional[np.ndarray] = None, nprobe: int = 8, metric: str = "cosine",
                 text_fields: Sequence[str] = (), nlist: Optional[int] = None, seed: int = 1234,
                 bm25: Optional[BM25Params] = None, index_version: int = 0):
        x, keep = prepare_vectors(vectors, metric)
        ids = np.asarray([str(i) for i in ids], dtype=object)[keep]
        meta = (metadata.reset_index(drop=True)[keep].reset_index(drop=True)
                if metadata is not None else pd.DataFrame(index=range(len(ids))))
        self.metric = metric
        self.ids, self.x, self.meta = ids, x, meta
        self._row = {i: r for r, i in enumerate(ids)}
        if len(self._row) != len(ids):
            raise ValueError("ids must be unique")
        if centroids is None and not len(x):
            centroids = np.empty((0, x.shape[1]), dtype=np.float32)
        elif centroids is None:
            k = nlist or IndexConfig(min_rows_for_index=0).resolve_nlist(len(x))
            centroids = train_centroids(x, int(min(k, max(1, len(x) // 39))), metric, "auto", 5, seed).centroids
        self.centroids = np.asarray(centroids, dtype="float32")
        lab = assign(x, self.centroids, metric)[1] if len(x) else np.empty(0, dtype=np.int64)
        self.labels = lab.ravel()
        order = np.argsort(self.labels, kind="stable")
        self._order = order
        sl = self.labels[order]
        nl = len(self.centroids)
        self._starts = np.searchsorted(sl, np.arange(nl), "left")
        self._ends = np.searchsorted(sl, np.arange(nl), "right")
        self.nprobe = int(nprobe)
        self.index_version = index_version
        self.text_fields = list(text_fields)
        self.bm25 = None
        if self.text_fields:
            missing = [f for f in self.text_fields if f not in self.meta.columns]
            if missing:
                raise ValueError(f"text fields not in metadata: {missing}")
            texts = self.meta[self.text_fields].fillna("").astype(str).agg(" ".join, axis=1)
            self.bm25 = BM25Index.build(texts.tolist(), bm25)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_pandas(cls, df: pd.DataFrame, id_column: str = "id", vector_column: str = "embedding",
                    **kw) -> "MemoryBackend":
        meta = df.drop(columns=[vector_column])
        vecs = (np.vstack([np.asarray(v, dtype="float32") for v in df[vector_column].values])
                if len(df) else np.empty((0, 0), dtype=np.float32))
        return cls(df[id_column].values, vecs, meta.rename(columns={id_column: "id"}) if id_column != "id" else meta,
                   **kw)

    @classmethod
    def from_store(cls, store, source_pdf: pd.DataFrame, id_column: str = "id",
                   vector_column: str = "embedding", **kw) -> "MemoryBackend":
        """Reuse the ACTIVE index's centroids and nprobe (no retraining): source_pdf is the
        source table as pandas (e.g. spark.table(src).toPandas() for a few million rows)."""
        st = store.read_state()
        if st is None:
            raise RuntimeError("no active index; run full_index first")
        return cls.from_pandas(source_pdf, id_column, vector_column, centroids=store.load_centroids(st.index_version),
                               nprobe=st.nprobe, metric=st.metric, index_version=st.index_version, **kw)

    # ------------------------------------------------------------------ contract
    def index_info(self):
        return {"dim": int(self.x.shape[1]), "nlist": int(len(self.centroids)), "nprobe": self.nprobe,
                "metric": self.metric, "index_version": self.index_version}

    def total_rows(self):
        return int(len(self.ids))

    def _mask(self, flt: Optional[Expr]):
        return None if flt is None else to_pandas_mask(flt, self.meta).to_numpy()

    def count(self, flt):
        m = self._mask(flt)
        return self.total_rows() if m is None else int(m.sum())

    def vector_search(self, query, k, nprobe, flt, exact):
        q = np.asarray(query, dtype="float64")
        if self.metric == "cosine":
            q = l2_normalize(q)
        if not len(self.ids):
            return pd.DataFrame({"id": pd.Series(dtype=object), "score": pd.Series(dtype=float)}), {"rows_scanned": 0}
        mask = self._mask(flt)
        if exact:
            rows = np.arange(len(self.ids)) if mask is None else np.flatnonzero(mask)
        else:
            p = max(1, int(min(nprobe or self.nprobe, len(self.centroids))))
            _, probes = assign(q[None, :], self.centroids, self.metric, topn=p)
            rows = np.concatenate([self._order[self._starts[c]:self._ends[c]] for c in np.ravel(probes)])
            if mask is not None:
                rows = rows[mask[rows]]
        info = {"rows_scanned": int(len(rows))}
        if not len(rows):
            return pd.DataFrame({"id": pd.Series(dtype=object), "score": pd.Series(dtype=float)}), info
        v = self.x[rows]
        s = v @ q if self.metric == "cosine" else -((v - q) ** 2).sum(1)
        top = np.lexsort((self.ids[rows].astype(str), -s))[:k]
        return pd.DataFrame({"id": self.ids[rows[top]], "score": s[top].astype("float64")}), info

    def set_bm25(self, params):
        if self.bm25 is not None:
            self.bm25.params = params

    def keyword_search(self, terms, k, flt):
        if self.bm25 is None:
            raise ValueError("no text_fields configured for this backend: keyword search unavailable")
        scores = self.bm25.score(terms, self._mask(flt))
        if not scores:
            return pd.DataFrame({"id": pd.Series(dtype=object), "score": pd.Series(dtype=float)})
        rows = np.fromiter(scores.keys(), dtype="int64")
        vals = np.fromiter(scores.values(), dtype="float64")
        top = np.lexsort((self.ids[rows].astype(str), -vals))[:k]
        return pd.DataFrame({"id": self.ids[rows[top]], "score": vals[top]})

    def filter_ids(self, ids, flt):
        m = self._mask(flt)
        return {i for i in ids if i in self._row and m[self._row[i]]}

    def fetch(self, ids, columns):
        rows = [self._row[i] for i in ids if i in self._row]
        cols = [c for c in columns if c != "id"]
        missing = [c for c in cols if c not in self.meta.columns]
        if missing:
            raise ValueError(f"unknown fields: {missing}")
        out = self.meta.iloc[rows][cols].copy() if cols else pd.DataFrame(index=range(len(rows)))
        out.insert(0, "id", self.ids[rows])
        return out.reset_index(drop=True)
