"""SearchClient: query planning shared by every backend.

Pipeline for one request (each stage is timed in debug output):

    1. vectorize   VectorQuery.text -> vector with the profile's vectorizer (model checked)
    2. retrieve    per vector query: IVF or exact, with the filter mode applied
                   keyword query: BM25 over the text fields, filter always applied first
    3. threshold   per vector query: min_score on cosine similarity
    4. fuse        one list: keep its own score; several lists: weighted RRF (k=60)
    5. min_score   on the final score
    6. rerank      optional: top `rerank_window` re-ordered by the reranker, 0-4 scores
    7. page        skip / top, then fetch `select` columns for the returned page only
"""
from __future__ import annotations

import math
import time
from numbers import Integral
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from fabric_vecindex.config import QUERY_EFFORT_NPROBE_FACTOR

from .backends.base import SearchBackend
from .documents._capabilities import preview_enabled, require_preview
from .filters import Expr, check_fields, parse_filter, to_odata
from .fusion import rrf
from .profile import SearchProfile
from .request import SearchRequest, SearchResults, VectorQuery
from .rerankers import Reranker
from .text import query_terms
from .vectorizers import Vectorizer, check_compatible


def _empty():
    return pd.DataFrame({"id": pd.Series(dtype=object), "score": pd.Series(dtype=float)})


class SearchClient:
    def __init__(self, backend: SearchBackend, profile: Optional[SearchProfile] = None,
                 vectorizer: Optional[Vectorizer] = None, reranker: Optional[Reranker] = None):
        self._preview_enabled = preview_enabled()
        self.backend = backend
        self.profile = profile or SearchProfile()
        self.vectorizer = vectorizer
        self.reranker = reranker
        self._counts: Dict[str, Tuple[float, int]] = {}
        from .text import BM25Params
        backend.set_bm25(BM25Params(self.profile.bm25_k1, self.profile.bm25_b))
        info = backend.index_info()
        if vectorizer is not None:
            check_compatible(vectorizer.spec, self.profile.vectorizer, self._query_dimension(info))

    def _check_rerank_profile(self):
        if self.reranker is None:
            raise ValueError("rerank=True needs a reranker: pass reranker= to SearchClient")
        if not self.profile.rerank_field:
            raise ValueError("profile has no content_field / text_fields for the reranker to read")
        require_preview("semantic_reranking", enabled=self._preview_enabled)

    # ------------------------------------------------------------------ public API
    def search(self, request: Optional[SearchRequest] = None, **kw) -> SearchResults:
        """client.search(SearchRequest(...)) or client.search(search="...", vector_queries=[...], top=5, ...)."""
        req = request or SearchRequest(**kw)
        p, dbg, t0 = self.profile, {"stages": {}}, time.perf_counter()
        if req.top > p.max_top or req.skip > p.max_skip:
            raise ValueError(f"top <= {p.max_top} and skip <= {p.max_skip} (profile limits)")
        p.check_select(req.select)
        flt = parse_filter(req.filter)
        check_fields(flt, list(p.filterable_fields) if p.filterable_fields else None)
        if flt is not None and not p.filterable_fields:
            raise ValueError("this profile has no filterable_fields: ask the admin to enable filtering")
        dbg["filter"] = to_odata(flt)
        need = req.skip + req.top
        page_need = need if len(req.vector_queries) == 1 and not req.search else 0
        cuts = []
        for vq in req.vector_queries:
            k = max(vq.k_nearest, page_need)
            fetch_k = k
            if flt is not None and req.filter_mode == "postFilter" and not vq.exhaustive:
                fetch_k = self._post_filter_cut(k)
            cuts.append((k, fetch_k))

        if req.rerank:
            self._check_rerank_profile()
        if any(vq.vector is None for vq in req.vector_queries):
            if self.vectorizer is None:
                raise ValueError("VectorQuery(text=...) needs a vectorizer: pass vectorizer= to SearchClient")
            require_preview("vectorizable_text_query", enabled=self._preview_enabled)

        # 1. vectorize
        t = time.perf_counter()
        vectors = self._vectors(req.vector_queries)
        dbg["stages"]["vectorize_ms"] = _ms(t)

        # 2-3. retrieve
        lists, weights, names, per_query = [], [], [], []
        t = time.perf_counter()
        for i, (vq, q, (k, fetch_k)) in enumerate(zip(req.vector_queries, vectors, cuts)):
            name = vq.name or f"vector{i}"
            res, info = self._vector_list(q, vq, k, fetch_k, flt, req.filter_mode)
            if vq.min_score is not None:
                res = res[res["score"] >= vq.min_score]
            info["name"], info["returned"] = name, int(len(res))
            per_query.append(info)
            lists.append(res.reset_index(drop=True)); weights.append(vq.weight); names.append(name)
        dbg["stages"]["vector_ms"] = _ms(t)
        dbg["vector_queries"] = per_query
        if req.search:
            t = time.perf_counter()
            terms = query_terms(req.search)
            k = max(req.keyword_k, need if not req.vector_queries else 0)
            kw_res = self.backend.keyword_search(terms, k, flt) if terms else _empty()
            dbg["stages"]["keyword_ms"] = _ms(t)
            dbg["keyword"] = {"terms": terms, "returned": int(len(kw_res))}
            lists.append(kw_res.reset_index(drop=True)); weights.append(req.text_weight); names.append("text")

        # 4. fuse
        if len(lists) == 1:
            fused = lists[0].copy()
            fused[f"{names[0]}_score"] = fused["score"]
            dbg["scoring"] = "bm25" if names[0] == "text" else "similarity"
        else:
            fused = rrf(lists, weights, names, p.rrf_k)
            dbg["scoring"] = f"rrf(k={p.rrf_k})"

        # 5. threshold on the final score
        if req.min_score is not None:
            fused = fused[fused["score"] >= req.min_score]

        # 6. rerank
        if req.rerank:
            t = time.perf_counter()
            fused = self._rerank(fused, req, dbg)
            dbg["stages"]["rerank_ms"] = _ms(t)

        fused = fused.reset_index(drop=True)
        fused.insert(1, "rank", np.arange(1, len(fused) + 1))
        page = fused.iloc[req.skip:req.skip + req.top].reset_index(drop=True)

        # 7. fetch selected fields for the page only
        if req.select and len(page):
            t = time.perf_counter()
            cols = [c for c in req.select if c not in page.columns]
            if cols:
                extra = self.backend.fetch(page["id"].tolist(), cols)
                page = page.merge(extra, on="id", how="left")
            dbg["stages"]["fetch_ms"] = _ms(t)

        total = None
        if req.include_total_count:
            total = self._count(flt) if flt is not None else self.backend.total_rows()
        dbg["stages"]["total_ms"] = _ms(t0)
        return SearchResults(page, total, dbg if req.debug else {})

    # ------------------------------------------------------------------ stages
    def _query_dimension(self, info=None):
        lookup = getattr(self.backend, "query_dimension", None)
        if callable(lookup):
            return lookup(info)
        return (self.backend.index_info() if info is None else info).get("dim")

    def _vectors(self, vqs: Sequence[VectorQuery]) -> List[np.ndarray]:
        if not vqs:
            return []
        dim = self._query_dimension()
        texts = [vq.text for vq in vqs if vq.vector is None]
        emb = iter(())
        if texts:
            if self.vectorizer is None:
                raise ValueError("VectorQuery(text=...) needs a vectorizer: pass vectorizer= to SearchClient")
            emb = iter(self.vectorizer.embed(texts))
        out = []
        for vq in vqs:
            v = np.asarray(vq.vector if vq.vector is not None else next(emb), dtype="float32").ravel()
            if dim and v.shape[0] != dim:
                raise ValueError(f"query vector has {v.shape[0]} dimensions, index has {dim}")
            if not np.isfinite(v).all():
                raise ValueError("query vector contains NaN / inf")
            if self.backend.metric == "cosine":
                n = float(np.linalg.norm(v))
                if n == 0:
                    raise ValueError("zero-length query vector: cosine similarity is undefined")
                v = v / n
            out.append(v)
        return out

    def _nprobe(self, vq: VectorQuery, info: dict) -> int:
        if vq.nprobe:
            return int(min(vq.nprobe, info["nlist"]))
        f = QUERY_EFFORT_NPROBE_FACTOR.get(vq.effort or "balanced")
        if f is None:
            raise ValueError(f"effort must be one of {tuple(QUERY_EFFORT_NPROBE_FACTOR)}")
        return int(min(info["nlist"], max(1, round(info["nprobe"] * f))))

    def _count(self, flt: Expr) -> int:
        key, ttl = to_odata(flt), self.profile.filters.count_cache_seconds
        hit = self._counts.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        n = int(self.backend.count(flt))
        self._counts[key] = (time.time(), n)
        return n

    def _post_filter_cut(self, k: int) -> int:
        factor = self.profile.filters.post_filter_overfetch
        limit = getattr(self.backend, "max_post_filter_candidates", None)
        if limit is None:
            return k * factor
        # Use Python integers for integral operands so fixed-width scalars cannot wrap.
        cut = (int(k) if isinstance(k, Integral) else k) * (int(factor) if isinstance(factor, Integral) else factor)
        if cut > limit:
            raise ValueError(f"postFilter permits at most {limit:,} candidates per vector query; "
                             "reduce k_nearest, skip/top, or post_filter_overfetch")
        return cut

    def _vector_list(self, q, vq: VectorQuery, k: int, fetch_k: int, flt: Optional[Expr], mode: str):
        tune, be = self.profile.filters, self.backend
        info = {"mode": mode if flt is not None else "none", "nprobe": None}
        if vq.exhaustive:
            res, i2 = be.vector_search(q, k, None, flt, exact=True)
            info.update(i2, strategy="exhaustive")
            return res, info
        index_info = be.index_info()
        # Default routes, including adaptive exact scans, must not bypass the active generation.
        check = getattr(be, "check_indexed_query", None)
        if callable(check):
            check(index_info, q)
        unindexed = index_info.get("index_version") is None and index_info["nlist"] == 0
        nprobe = None if unindexed else self._nprobe(vq, index_info)
        nlist = index_info["nlist"]
        info["nprobe"] = nprobe
        if flt is None or (unindexed and mode == "preFilter"):
            res, i2 = be.vector_search(q, k, nprobe, flt, exact=False)
            info.update(i2, strategy=i2.get("path", "exact") if unindexed else "ivf")
            return res, info

        if mode == "preFilter":
            n_f, n = self._count(flt), max(be.total_rows(), 1)
            sel = n_f / n
            info.update(filtered_rows=n_f, selectivity=round(sel, 6))
            if n_f == 0:
                info["strategy"] = "empty"
                return _empty(), info
            if n_f <= tune.exact_max_rows or sel < tune.min_selectivity:
                res, i2 = be.vector_search(q, k, None, flt, exact=True)
                info.update(i2, strategy="exact-filtered")
                return res, info
            boost = min(tune.max_nprobe_boost, 1.0 / math.sqrt(sel))
            p = int(min(nlist, math.ceil(nprobe * boost)))
            while True:
                res, i2 = be.vector_search(q, k, p, flt, exact=False)
                if len(res) >= k or p >= nlist:
                    break
                p = min(nlist, p * 2)             # too few filtered rows in the probed lists: widen
            info.update(i2, strategy="ivf-prefilter", nprobe=p)
            return res, info

        # post filters: ANN first, filter after
        res, i2 = be.vector_search(q, fetch_k, nprobe, None, exact=False)
        keep = be.filter_ids(res["id"].tolist(), flt) if len(res) else set()
        res = res[res["id"].isin(keep)].head(k)
        info.update(i2, strategy=mode, candidates=int(fetch_k))
        return res, info

    def _rerank(self, fused: pd.DataFrame, req: SearchRequest, dbg: dict) -> pd.DataFrame:
        field = self.profile.rerank_field
        query = req.rerank_query or req.search or next((v.text for v in req.vector_queries if v.text), None)
        if not query:
            raise ValueError("rerank needs query text: set search=, rerank_query= or a text vector query")
        w = req.rerank_window or self.profile.rerank_window
        head, tail = fused.iloc[:w].copy(), fused.iloc[w:].copy()
        if not len(head):
            fused["reranker_score"] = pd.Series(dtype=float)
            return fused
        docs = self.backend.fetch(head["id"].tolist(), [field]).set_index("id")[field]
        texts = [None if pd.isna(x) else str(x) for x in head["id"].map(docs)]
        head["reranker_score"] = self.reranker.score(query, [t or "" for t in texts])
        head = head.sort_values(["reranker_score", "score"], ascending=[False, False], kind="stable")
        if req.min_reranker_score is not None:
            head = head[head["reranker_score"] >= req.min_reranker_score]
            tail = tail.iloc[0:0]           # thresholded rerank returns only graded results, like AI Search
        tail["reranker_score"] = np.nan
        dbg["rerank"] = {"reranker": getattr(self.reranker, "name", "reranker"), "window": int(w),
                         "reranked": int(len(texts))}
        return pd.concat([head, tail], ignore_index=True)


def _ms(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 2)
