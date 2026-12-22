"""Validation for the preview features (used by notebook 05).

filtered_recall   For each filter x filter mode: recall@k of the filtered approximate search
                  against exhaustive (exact) filtered search, the strategy the planner chose,
                  latency and how often fewer than k results came back.
relevance_report  With labelled queries (query text / vector + relevant ids): recall@k, MRR and
                  nDCG@k for vector-only, keyword-only, hybrid and hybrid + rerank, so you can
                  see whether hybrid / rerank pay off on YOUR data before switching them on.
"""
from __future__ import annotations

import math
import time
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .client import SearchClient
from .request import FILTER_MODES, SearchRequest, VectorQuery


def filtered_recall(client: SearchClient, queries: np.ndarray, filters: Sequence, k: int = 10,
                    modes: Sequence[str] = FILTER_MODES, effort: Optional[str] = None) -> pd.DataFrame:
    rows = []
    for flt in filters:
        truth = [set(client.search(vector_queries=[VectorQuery(vector=q, k_nearest=k, exhaustive=True)],
                                   filter=flt, top=k).ids()) for q in queries]
        for mode in modes:
            rec, lat, short, strat = [], [], 0, {}
            for q, t in zip(queries, truth):
                t0 = time.perf_counter()
                r = client.search(vector_queries=[VectorQuery(vector=q, k_nearest=k, effort=effort)],
                                  filter=flt, filter_mode=mode, top=k, debug=True)
                lat.append((time.perf_counter() - t0) * 1000)
                got = set(r.ids())
                rec.append(len(got & t) / max(len(t), 1))
                short += len(got) < min(k, len(t))
                s = r.debug["vector_queries"][0].get("strategy", "?")
                strat[s] = strat.get(s, 0) + 1
            rows.append({"filter": str(flt), "mode": mode, f"recall@{k}": float(np.mean(rec)),
                         "short_result_rate": short / max(len(queries), 1),
                         "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                         "strategy": max(strat, key=strat.get)})
    return pd.DataFrame(rows)


def _metrics(ranked: List[str], relevant: set, k: int):
    top = ranked[:k]
    hits = [1 if i in relevant else 0 for i in top]
    recall = sum(hits) / max(len(relevant), 1)
    rr = next((1.0 / (r + 1) for r, h in enumerate(hits) if h), 0.0)
    dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
    idcg = sum(1 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return recall, rr, dcg / idcg if idcg else 0.0


def relevance_report(client: SearchClient, labelled: Iterable[dict], k: int = 10,
                     with_rerank: bool = False) -> pd.DataFrame:
    """Report labelled retrieval metrics. Text-only items need a vectorizer.

    ``with_rerank`` requires opt-in on the supplied client, checked before any search.
    """
    configs = {"vector": dict(keyword=False, vector=True), "keyword": dict(keyword=True, vector=False),
               "hybrid": dict(keyword=True, vector=True)}
    if with_rerank:
        client._check_rerank_profile()
        configs["hybrid+rerank"] = dict(keyword=True, vector=True, rerank=True)
    acc = {c: [] for c in configs}
    for item in labelled:
        rel = {str(i) for i in item["relevant"]}
        vq = VectorQuery(vector=item.get("vector"), text=None if item.get("vector") is not None else item["text"],
                         k_nearest=max(50, k))
        for name, c in configs.items():
            req = SearchRequest(search=item.get("text") if c["keyword"] else None,
                                vector_queries=[vq] if c["vector"] else [], top=k,
                                rerank=c.get("rerank", False), rerank_query=item.get("text"))
            acc[name].append(_metrics(client.search(req).ids(), rel, k))
    return pd.DataFrame([{"retrieval": n, f"recall@{k}": float(np.mean([m[0] for m in v])),
                          "MRR": float(np.mean([m[1] for m in v])), f"nDCG@{k}": float(np.mean([m[2] for m in v])),
                          "queries": len(v)} for n, v in acc.items() if v])
