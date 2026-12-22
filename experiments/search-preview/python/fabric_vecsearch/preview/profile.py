"""SearchProfile: the admin-owned settings that sit next to an index.

It answers "how may this index be queried": which columns are searchable (BM25),
filterable and returnable, which embedding model produced the vectors, and the
tuning knobs for filtered search, fusion and reranking. It plays the role of the
AI Search index schema attributes (searchable / filterable / retrievable) plus the
vectorizer and semantic configuration.

Store it as JSON in OneLake (e.g. the Lakehouse Files area) so every notebook,
pipeline and agent queries the index the same way.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .vectorizers import VectorizerSpec

FIELD_TYPES = ("string", "int", "float", "bool", "datetime")


@dataclass
class FilterTuning:
    """Admin thresholds for pre-filtered vector search (see docs/03-filters.md)."""
    exact_max_rows: int = 20_000        # filtered set this small: scan it exactly (recall 1.0, still fast)
    min_selectivity: float = 0.01       # filter keeps < 1% of rows: exact scan of the filtered set
    max_nprobe_boost: float = 8.0       # cap on nprobe x 1/sqrt(selectivity) for selective filters
    post_filter_overfetch: int = 5      # postFilter retrieves k x this before filtering
    count_cache_seconds: int = 300      # reuse a filter's row count for this long


@dataclass
class SearchProfile:
    name: str = "default"
    text_fields: List[str] = field(default_factory=list)          # searchable (BM25) columns
    content_field: Optional[str] = None                            # text the reranker reads; default text_fields[0]
    filterable_fields: Dict[str, str] = field(default_factory=dict)  # column -> type
    retrievable_fields: Optional[List[str]] = None                 # None = any source column may be selected
    vectorizer: Optional[VectorizerSpec] = None                    # model that produced the stored vectors
    rrf_k: int = 60
    rerank_window: int = 50
    max_top: int = 1000
    max_skip: int = 10_000
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    filters: FilterTuning = field(default_factory=FilterTuning)

    def __post_init__(self):
        for c, t in self.filterable_fields.items():
            if t not in FIELD_TYPES:
                raise ValueError(f"filterable field {c!r}: type must be one of {FIELD_TYPES}")
        if isinstance(self.vectorizer, dict):
            self.vectorizer = VectorizerSpec.from_dict(self.vectorizer)
        if isinstance(self.filters, dict):
            self.filters = FilterTuning(**self.filters)

    @property
    def rerank_field(self) -> Optional[str]:
        return self.content_field or (self.text_fields[0] if self.text_fields else None)

    def check_select(self, select: Optional[List[str]]) -> None:
        if select and self.retrievable_fields is not None:
            bad = sorted(set(select) - set(self.retrievable_fields))
            if bad:
                raise ValueError(f"fields not retrievable in this profile: {bad}")

    # ---------------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        d = asdict(self)
        d["schema"] = "fabric_vecsearch.preview/profile/v1"
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "SearchProfile":
        d = dict(d)
        d.pop("schema", None)
        return cls(**d)

    def save(self, path: str) -> None:
        """Write JSON, e.g. /lakehouse/default/Files/vecsearch/docs.profile.json (atomic replace)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "SearchProfile":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
