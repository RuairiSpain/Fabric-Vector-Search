"""What a store must provide for the preview search features.

Backends do retrieval only (vector, keyword, filter, fetch). Planning, fusion,
thresholds, reranking and paging live in SearchClient, so every store behaves the
same and the in-memory backend is an exact reference for the Spark / KQL ones.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..filters import Expr


class SearchBackend(ABC):
    metric: str = "cosine"

    @abstractmethod
    def index_info(self) -> dict:
        """Return dim, nlist, nprobe, metric and index_version; use version=None and nlist=0 if unindexed."""

    def query_dimension(self, index_info: Optional[dict] = None) -> Optional[int]:
        """Source vector width, if known without choosing an indexed retrieval path."""
        if index_info is None:
            index_info = self.index_info()
        return index_info.get("dim")

    def check_indexed_query(self, index_info: dict, query: np.ndarray) -> None:
        """Reject a default-route query that the active generation cannot serve; exhaustive requests skip this."""

    @abstractmethod
    def total_rows(self) -> int: ...

    @abstractmethod
    def count(self, flt: Optional[Expr]) -> int:
        """Rows of the source that pass the filter."""

    @abstractmethod
    def vector_search(self, query: np.ndarray, k: int, nprobe: Optional[int], flt: Optional[Expr],
                      exact: bool) -> Tuple[pd.DataFrame, dict]:
        """Top-k (id, score) best first. query is already unit length for cosine.

        exact=False: IVF over `nprobe` lists, filter applied inside the probed lists (pre-filter),
                     plus rows not yet indexed (freshness tail) where the store has them.
        exact=True : brute force over the (filtered) source.
        Returns (frame, info) where info holds e.g. rows_scanned.
        """

    @abstractmethod
    def keyword_search(self, terms: Sequence[str], k: int, flt: Optional[Expr]) -> pd.DataFrame:
        """BM25 top-k (id, score) best first."""

    @abstractmethod
    def filter_ids(self, ids: Sequence[str], flt: Expr) -> set:
        """Subset of ids whose source rows pass the filter (post-filtering)."""

    def set_bm25(self, params) -> None:
        """Apply the profile's BM25 k1 / b (called by SearchClient)."""
        self.bm25 = params

    @abstractmethod
    def fetch(self, ids: Sequence[str], columns: Sequence[str]) -> pd.DataFrame:
        """Source columns for ids: frame with 'id' + columns (missing ids absent)."""
