"""Engine-neutral search plan built from AI Search style arguments."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from numbers import Integral, Real
from typing import Any, Callable, List, Optional, Tuple

from .._limits import MAX_VECTOR_CANDIDATES

EFFORT_FACTOR = {"fast": 0.5, "balanced": 1.0, "accurate": 2.0}  # same as fabric_vecindex.config
MAX_VECTOR_RECALL = 1000
MAX_TEXT_RECALL = 10_000
POST_FILTER_OVERFETCH = 5


def recall_size(value, name, maximum):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in 1..{maximum}")
    return int(value)


def oversampling_factor(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 1 <= value <= MAX_VECTOR_CANDIDATES:
        raise ValueError(f"oversampling must be a finite number in 1..{MAX_VECTOR_CANDIDATES}")
    return float(value)


@dataclass
class VectorLeg:
    name: str                       # v0, v1, ...
    field: str                      # vector field (column)
    vector: Optional[List[float]]   # set after vectorization
    k: int
    weight: float = 1.0
    exhaustive: bool = False
    min_similarity: Optional[float] = None
    min_search_score: Optional[float] = None
    effort: Optional[str] = None
    nprobe: Optional[int] = None
    metric: str = "cosine"
    text: Optional[str] = None      # VectorizableTextQuery text (vectorized by the client)
    image_url: Optional[str] = None  # VectorizableImageUrlQuery (tier 3)
    image_b64: Optional[str] = None  # VectorizableImageBinaryQuery (tier 3)
    filter: Any = None              # filter_override (_odata node); None = the request filter
    own_filter: bool = False        # True when filter_override was given
    compression: Any = None         # _quant.CompressionSpec
    oversampling: Optional[float] = None
    dims: int = 0
    rewrite_of: Optional[str] = None

    def candidate_limit(self, mode, filtered):
        k = recall_size(self.k, "k_nearest_neighbors", MAX_VECTOR_RECALL)
        if self.exhaustive:
            return k
        if self.compression is not None:
            factor = self.oversampling if self.oversampling is not None else self.compression.oversampling
            limit = math.ceil(k * oversampling_factor(factor))
        elif mode == "postFilter" and filtered:
            limit = k * POST_FILTER_OVERFETCH
        else:
            limit = k
        return recall_size(limit, "vector candidate cutoff", MAX_VECTOR_CANDIDATES)


@dataclass
class TextLeg:
    terms: List[str]                # scoring tokens (analyzed)
    fields: List[str]
    k: int
    mode: str = "any"               # any | all
    weight: float = 1.0
    query: Any = None               # _query.TextQuery (predicate + scoring)
    name: str = "kw"
    field_weights: Optional[dict] = None   # scoring profile text weights {path: weight}
    source_text: Optional[str] = None


@dataclass
class Plan:
    index: Any                                   # indexes.models.SearchIndex
    vectors: List[VectorLeg] = field(default_factory=list)
    text: Optional[TextLeg] = None
    filter: Any = None                           # preview.filters.Expr
    filter_mode: str = "preFilter"
    window: int = 50                             # ranked ids kept for paging
    skip: int = 0
    top: int = 50
    page_size: int = 50
    fetch_from: int = 0                          # docs fetched inline with the first call: ranks (from, from+count]
    fetch_count: int = 50
    select: List[str] = field(default_factory=list)
    include_total_count: bool = False
    order_by: List[Tuple[str, bool]] = field(default_factory=list)   # (field, descending)
    semantic: Any = None                         # SemanticConfiguration
    rerank_query: Optional[str] = None
    rerank_window: int = 50
    debug: bool = False
    rrf_k: int = 60
    # tier 2 / 3 / 4
    extra_text: List[TextLeg] = field(default_factory=list)     # query rewrites
    facets: List[Any] = field(default_factory=list)             # _relevance.FacetSpec
    facet_mode: str = "countRetrievableResults"
    highlight: Optional[Tuple[List[Tuple[str, int]], str, str]] = None
    scoring_profile: Any = None
    scoring_params: dict = field(default_factory=dict)
    captions: Optional[Tuple[str, bool]] = None
    answers: Optional[Tuple[str, int, float]] = None
    rewrites: int = 0
    rewrite_source: Optional[str] = None
    speller: Optional[str] = None
    search_text: Optional[str] = None
    query_syntax: str = "simple"
    search_fields: List[str] = field(default_factory=list)
    security: Any = None                                        # _odata node added by the runtime (tier 4)
    elevated: bool = False
    rank_pool: Optional[int] = None              # fixed relevance candidate window for explicit field ordering
    sort_select: List[str] = field(default_factory=list)  # extra internal scalar values for client ordering

    def effective_filter(self, leg: Optional[VectorLeg] = None):
        from ._odata import conj
        base = leg.filter if (leg is not None and leg.own_filter) else self.filter
        return conj(base, self.security)

    @property
    def browse(self) -> bool:
        return not self.vectors and self.text is None and not self.extra_text

    @property
    def scoring_functions(self) -> bool:
        return bool(self.scoring_profile and self.scoring_profile.functions)

    @property
    def client_order(self) -> bool:
        return bool(self.order_by and (self.semantic is not None or self.scoring_functions))

    def validate_recall(self):
        for leg in self.vectors:
            leg.candidate_limit("preFilter" if self.security is not None else self.filter_mode,
                                self.effective_filter(leg) is not None)
        for leg in ([self.text] if self.text is not None else []) + self.extra_text:
            recall_size(leg.k, "max_text_recall_size", MAX_TEXT_RECALL)


@dataclass
class RankedResult:
    hits: List[dict]                 # [{"id", "score", "rank"}] for the whole window, best first
    docs: dict                       # id -> document (for the ranks fetched so far)
    count: Optional[int] = None
    debug: dict = field(default_factory=dict)
    facets: Optional[dict] = None
    answers: Optional[list] = None
    snapshot_fetch: Optional[Callable] = field(default=None, repr=False)
    order_applied: bool = False


def order_hits(hits, plan, rows):
    """Stable field ordering over the existing relevance order."""
    from ._odata import _utc

    def datetime_key(value):
        if isinstance(value, datetime):
            utc = _utc(value)
            return utc.replace(microsecond=0), Decimal(utc.microsecond).scaleb(-6)
        match = re.fullmatch(r"(\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:?\d\d)?", value)
        if match is None:
            raise ValueError("invalid datetime sort value")
        date, fraction, zone = match.groups()
        return _utc(datetime.fromisoformat(date + (zone or "").replace("Z", "+00:00"))), Decimal("0." + (fraction or "0"))

    for field, descending in reversed(plan.order_by):
        datetime_field = plan.index.field(field).type == "Edm.DateTimeOffset"

        def key(hit):
            value = rows[hit["id"]].get(field)
            if datetime_field and value == "":
                value = None
            if datetime_field and value is not None:
                value = datetime_key(value)
            return value is None, value

        hits.sort(key=key, reverse=descending)
