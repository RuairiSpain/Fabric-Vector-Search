"""Query models with the names, constructor keywords and enum values of
azure.search.documents.models, so request-building code moves over unchanged.

Fabric-only additions are prefixed `fabric_` (search effort / nprobe for the IVF index).
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Sequence


class _CaseInsensitiveEnum(str, Enum):
    @classmethod
    def _missing_(cls, value):
        for m in cls:
            if isinstance(value, str) and m.value.lower() == value.lower():
                return m
        return None

    def __str__(self):
        return self.value


class VectorFilterMode(_CaseInsensitiveEnum):
    PRE_FILTER = "preFilter"
    POST_FILTER = "postFilter"
    STRICT_POST_FILTER = "strictPostFilter"


class QueryType(_CaseInsensitiveEnum):
    SIMPLE = "simple"
    FULL = "full"          # Lucene syntax: tier 2
    SEMANTIC = "semantic"  # second-stage reranker from the index's semantic configuration


class SearchMode(_CaseInsensitiveEnum):
    ANY = "any"
    ALL = "all"


class QueryAnswerType(_CaseInsensitiveEnum):
    NONE = "none"
    EXTRACTIVE = "extractive"


class QueryCaptionType(_CaseInsensitiveEnum):
    NONE = "none"
    EXTRACTIVE = "extractive"


class QueryDebugMode(_CaseInsensitiveEnum):
    DISABLED = "disabled"
    ALL = "all"
    VECTOR = "vector"
    SEMANTIC = "semantic"


class HybridCountAndFacetMode(_CaseInsensitiveEnum):
    COUNT_RETRIEVABLE_RESULTS = "countRetrievableResults"
    COUNT_ALL_RESULTS = "countAllResults"


class VectorThresholdKind(_CaseInsensitiveEnum):
    VECTOR_SIMILARITY = "vectorSimilarity"
    SEARCH_SCORE = "searchScore"


class _Model:
    def as_dict(self) -> Dict[str, Any]:
        return {k: (v.as_dict() if isinstance(v, _Model) else v) for k, v in vars(self).items() if v is not None}

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self.as_dict().items())})"

    def __eq__(self, other):
        return type(self) is type(other) and vars(self) == vars(other)


class VectorThreshold(_Model):
    kind: VectorThresholdKind


class VectorSimilarityThreshold(VectorThreshold):
    """Drop vector matches below this similarity (cosine: -1..1). Applied per vector query."""

    def __init__(self, *, value: float):
        self.kind = VectorThresholdKind.VECTOR_SIMILARITY
        self.value = float(value)


class SearchScoreThreshold(VectorThreshold):
    """Drop vector matches whose @search.score is below the value."""

    def __init__(self, *, value: float):
        self.kind = VectorThresholdKind.SEARCH_SCORE
        self.value = float(value)


class VectorQuery(_Model):
    """Base class. Keywords as in the Azure SDK; fabric_* are Fabric IVF extensions."""
    kind = "vector"

    def __init__(self, *, k_nearest_neighbors: Optional[int] = None, fields: Optional[str] = None,
                 exhaustive: Optional[bool] = None, oversampling: Optional[float] = None,
                 weight: Optional[float] = None, threshold: Optional[VectorThreshold] = None,
                 filter_override: Optional[str] = None, fabric_effort: Optional[str] = None,
                 fabric_nprobe: Optional[int] = None):
        self.k_nearest_neighbors = k_nearest_neighbors
        self.fields = fields
        self.exhaustive = exhaustive
        self.oversampling = oversampling
        self.weight = weight
        self.threshold = threshold
        self.filter_override = filter_override
        self.fabric_effort = fabric_effort      # fast | balanced | accurate (scales the tuned nprobe)
        self.fabric_nprobe = fabric_nprobe      # explicit number of IVF lists to probe


class VectorizedQuery(VectorQuery):
    kind = "vector"

    def __init__(self, *, vector: Sequence[float], **kwargs):
        super().__init__(**kwargs)
        self.vector = list(vector)


class VectorizableTextQuery(VectorQuery):
    """Text embedded by the vectorizer named in the field's vector search profile."""
    kind = "text"

    def __init__(self, *, text: str, query_rewrites: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.text = text
        self.query_rewrites = query_rewrites


class VectorizableImageUrlQuery(VectorQuery):
    """Image by URL, embedded by the field's multimodal vectorizer (AI Vision, Foundry / AML, web API)."""
    kind = "imageUrl"

    def __init__(self, *, url: str, **kwargs):
        super().__init__(**kwargs)
        self.url = url


class VectorizableImageBinaryQuery(VectorQuery):
    """Base64 image, embedded by the field's multimodal vectorizer (AI Vision, Foundry / AML, web API)."""
    kind = "imageBinary"

    def __init__(self, *, base64_image: str, **kwargs):
        super().__init__(**kwargs)
        self.base64_image = base64_image


class HybridSearch(_Model):
    def __init__(self, *, max_text_recall_size: Optional[int] = None,
                 count_and_facet_mode: Optional[HybridCountAndFacetMode] = None):
        self.max_text_recall_size = max_text_recall_size
        self.count_and_facet_mode = count_and_facet_mode


class QueryAnswerResult(_Model):
    """One semantic answer (search(..., query_answer='extractive')); get_answers() returns these."""

    def __init__(self, *, key: str, text: str, highlights: Optional[str] = None, score: Optional[float] = None):
        self.key = key
        self.text = text
        self.highlights = highlights
        self.score = score

    def __getitem__(self, k):
        return getattr(self, k)


class QueryCaptionResult(_Model):
    """One semantic caption (@search.captions) for a result."""

    def __init__(self, *, text: str, highlights: Optional[str] = None):
        self.text = text
        self.highlights = highlights

    def __getitem__(self, k):
        return getattr(self, k)


class AutocompleteMode(_CaseInsensitiveEnum):
    ONE_TERM = "oneTerm"
    TWO_TERMS = "twoTerms"
    ONE_TERM_WITH_CONTEXT = "oneTermWithContext"


class QuerySpellerType(_CaseInsensitiveEnum):
    NONE = "none"
    LEXICON = "lexicon"


class IndexingResult(_Model):
    def __init__(self, *, key: str, succeeded: bool, status_code: int, error_message: Optional[str] = None):
        self.key = key
        self.succeeded = succeeded
        self.status_code = status_code
        self.error_message = error_message


class IndexAction(dict):
    """{"@search.action": "upload" | "merge" | "mergeOrUpload" | "delete", ...document}"""


__all__ = ["VectorFilterMode", "QueryType", "SearchMode", "QueryAnswerType", "QueryCaptionType", "QueryDebugMode",
           "HybridCountAndFacetMode", "VectorThresholdKind", "VectorThreshold", "VectorSimilarityThreshold",
           "SearchScoreThreshold", "VectorQuery", "VectorizedQuery", "VectorizableTextQuery",
           "VectorizableImageUrlQuery", "VectorizableImageBinaryQuery", "HybridSearch", "IndexingResult",
           "QueryAnswerResult", "QueryCaptionResult", "AutocompleteMode", "QuerySpellerType",
           "IndexAction"]
