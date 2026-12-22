"""Measure search quality on your own data.

filtered_recall    recall@k and latency of approximate search against exhaustive search, for each filter and mode
relevance_report   recall@k, MRR and nDCG@k of vector, keyword, hybrid and semantic search on labelled queries
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..models import VectorQuery


def _percentile(values: Sequence[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(p * len(s)) - 1)] if s else 0.0


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def filtered_recall(client, queries: Iterable[Sequence[float]], filters: Sequence[Optional[str]] = (None,), *,
                    k: int = 10, vector_field: Optional[str] = None,
                    modes: Sequence[str] = ("preFilter", "postFilter", "strictPostFilter")) -> List[Dict[str, Any]]:
    """One row per filter and filter mode. short_results: share of queries that returned fewer rows than exist."""
    queries, key, out = [list(map(float, q)) for q in queries], client._index().key_field.name, []

    def run(q, flt, **kw):
        exhaustive = kw.pop("exhaustive", False)
        vq = VectorQuery(vector=q, k_nearest_neighbors=k, fields=vector_field, exhaustive=exhaustive)
        return {d[key] for d in client.search(vector_queries=[vq], filter=flt, top=k, select=[key], group_by="", **kw)}

    for flt in filters:
        truth = [run(q, flt, exhaustive=True) for q in queries]
        for mode in modes:
            recall, ms, short = [], [], 0
            for q, t in zip(queries, truth):
                start = time.perf_counter()
                got = run(q, flt, vector_filter_mode=mode)
                ms.append((time.perf_counter() - start) * 1000)
                recall.append(len(got & t) / len(t) if t else 1.0)
                short += len(got) < len(t)
            out.append({"filter": flt, "mode": mode, "recall": _mean(recall), "short_results": short / max(1, len(queries)),
                        "p50_ms": _percentile(ms, .5), "p95_ms": _percentile(ms, .95)})
    return out


def ranking_metrics(ranked: Sequence[str], relevant: Iterable[str], k: int) -> Dict[str, float]:
    """recall@k, reciprocal rank and nDCG@k of one ranked list of keys."""
    relevant = set(relevant)
    hits = [i in relevant for i in ranked[:k]]
    ideal = sum(1 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return {"recall": sum(hits) / max(1, len(relevant)),
            "mrr": next((1.0 / (r + 1) for r, h in enumerate(hits) if h), 0.0),
            "ndcg": sum(1 / math.log2(r + 2) for r, h in enumerate(hits) if h) / ideal if ideal else 0.0}


def relevance_report(client, labelled: Iterable[Dict[str, Any]], *, k: int = 10, vector_field: Optional[str] = None,
                     semantic: bool = False) -> List[Dict[str, Any]]:
    """labelled: [{"text": "...", "relevant": ["key", ...], "vector": [...] (optional)}].

    Without "vector" the index needs a vectorizer. When the index returns one result per source row (group_by
    in its search defaults), the keys are those of the rows, else of the documents. semantic=True also measures hybrid search with the
    semantic configuration of the index."""
    index = client._index()
    key = (index.search_defaults.group_by if index.search_defaults else None) or index.key_field.name
    modes = ["vector", "keyword", "hybrid"] + (["semantic"] if semantic else [])
    results: Dict[str, list] = {m: [] for m in modes}
    for item in labelled:
        kw = dict(k_nearest_neighbors=max(50, k), fields=vector_field)
        vq = VectorQuery(text=item["text"], **kw) if item.get("vector") is None else \
            VectorQuery(vector=item["vector"], **kw)
        for mode in modes:
            args: Dict[str, Any] = {"mode": "keyword"} if mode == "keyword" else {"vector_queries": [vq]}
            args["semantic"] = mode == "semantic"           # not the search defaults of the index
            docs = client.search(None if mode == "vector" else item["text"], top=k, select=[key], **args)
            results[mode].append(ranking_metrics([str(d[key]) for d in docs], map(str, item["relevant"]), k))
    return [{"retrieval": m, "queries": len(rows), **{name: _mean(r[name] for r in rows) for name in ("recall", "mrr", "ndcg")}}
            for m, rows in results.items()]
