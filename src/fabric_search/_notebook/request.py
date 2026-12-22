"""Request / response shapes, modelled on the Azure AI Search query API so that
habits and settings carry over:

    AI Search                         here
    ---------------------------------------------------------------
    search                            SearchRequest.search      (keyword / BM25 side)
    vectorQueries[].vector / .text    VectorQuery.vector / .text (text -> profile vectorizer)
    vectorQueries[].k                 VectorQuery.k_nearest
    vectorQueries[].weight            VectorQuery.weight        (RRF weight)
    vectorQueries[].exhaustive        VectorQuery.exhaustive    (exact search, ground truth)
    vectorQueries[].threshold         VectorQuery.min_score     (similarity threshold)
    filter / vectorFilterMode         filter / filter_mode      (preFilter | postFilter | strictPostFilter)
    top / skip / select / count       top / skip / select / include_total_count
    queryType=semantic                rerank=True               (pluggable reranker, 0-4 scores)
    rerankerThreshold                 min_reranker_score
    debug                             debug=True
    (no equivalent)                   VectorQuery.effort / nprobe (IVF search effort)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

FILTER_MODES = ("preFilter", "postFilter", "strictPostFilter")


@dataclass
class VectorQuery:
    vector: Optional[Sequence[float]] = None
    text: Optional[str] = None            # embedded with the profile's vectorizer
    k_nearest: int = 50                   # candidates this query contributes (fusion / rerank pool)
    weight: float = 1.0                   # RRF weight
    exhaustive: bool = False              # exact scan instead of IVF (ground truth, small filtered sets)
    min_score: Optional[float] = None     # similarity threshold (cosine: -1..1)
    effort: Optional[str] = None          # fast | balanced | accurate (scales the tuned nprobe)
    nprobe: Optional[int] = None          # explicit nprobe wins over effort
    name: Optional[str] = None            # label in the result columns, default vector0, vector1, ...

    def __post_init__(self):
        if self.vector is None and not self.text:
            raise ValueError("VectorQuery needs vector= or text=")
        if self.k_nearest < 1:
            raise ValueError("k_nearest must be >= 1")
        if self.weight < 0:
            raise ValueError("weight must be >= 0")


@dataclass
class SearchRequest:
    search: Optional[str] = None                       # keyword query (BM25)
    vector_queries: List[VectorQuery] = field(default_factory=list)
    filter: Any = None                                  # OData string or filters.field(...) expression
    filter_mode: str = "preFilter"
    top: int = 10
    skip: int = 0
    select: Optional[List[str]] = None                 # extra source columns to return
    keyword_k: int = 50                                 # BM25 candidates when fusing
    text_weight: float = 1.0                            # RRF weight of the keyword list
    min_score: Optional[float] = None                   # on the final score (similarity, BM25 or RRF)
    rerank: bool = False
    rerank_query: Optional[str] = None                  # default: search text, else first vector query's text
    rerank_window: Optional[int] = None                 # default: profile (50)
    min_reranker_score: Optional[float] = None
    include_total_count: bool = False
    debug: bool = False

    def __post_init__(self):
        if self.filter_mode not in FILTER_MODES:
            raise ValueError(f"filter_mode must be one of {FILTER_MODES}")
        if not self.search and not self.vector_queries:
            raise ValueError("give search= text, vector_queries=, or both (hybrid)")
        if self.top < 1 or self.skip < 0:
            raise ValueError("top must be >= 1 and skip >= 0")
        if isinstance(self.vector_queries, VectorQuery):
            self.vector_queries = [self.vector_queries]


@dataclass
class SearchResults:
    results: pd.DataFrame                  # id, score, [rank], per-retriever scores, [reranker_score], selected fields
    total_count: Optional[int] = None
    debug: Dict[str, Any] = field(default_factory=dict)

    def __len__(self):
        return len(self.results)

    def ids(self) -> List[str]:
        return self.results["id"].tolist()

    def to_records(self) -> List[dict]:
        return self.results.to_dict(orient="records")

    def _repr_html_(self):  # pragma: no cover - notebook display
        return self.results._repr_html_()
