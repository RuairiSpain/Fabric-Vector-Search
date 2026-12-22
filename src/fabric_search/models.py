"""What a query is made of and what the clients return."""
from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any, Dict, Optional, Sequence


class _Result:
    def as_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in vars(self).items() if v is not None}

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self.as_dict().items())})"

    def __eq__(self, other):
        return type(self) is type(other) and vars(self) == vars(other)


def odata(statement: str, **values: Any) -> str:
    """Put values into a filter: odata("category eq {c} and year ge {y}", c=user_input, y=2024). Each value
    becomes one literal, so text from a user cannot change the filter."""
    return statement.format(**{name: _literal(value) for name, value in values.items()})


def _literal(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, int) or isinstance(value, float) and math.isfinite(value):
        return str(value)
    if isinstance(value, datetime):
        value = value.astimezone(timezone.utc) if value.tzinfo else value
        return value.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%dT00:00:00Z")
    raise TypeError(f"a filter cannot hold a {type(value).__name__}")


class VectorQuery(_Result):
    """One nearest-neighbour query. Give exactly one of vector, text, image_url or image_base64; text and
    images are embedded by the vectorizer of the field's vector profile.

    fields               vector field, or several separated by commas (default: the first vector field)
    k_nearest_neighbors  results this query contributes before fusion
    exhaustive           compare with every row
    weight               share of this query in hybrid fusion (default 1)
    min_similarity       drop matches below this similarity (cosine: -1..1)
    min_score            drop matches below this @search.score
    filter               a filter for this query only, instead of the filter of search()
    oversampling         candidates per result on compressed fields
    effort               "fast", "balanced" or "accurate"; nprobe sets the number of clusters directly
    query_rewrites       "generative|count-3": also search for rewritten versions of text"""

    def __init__(self, *, vector: Optional[Sequence[float]] = None, text: Optional[str] = None,
                 image_url: Optional[str] = None, image_base64: Optional[str] = None,
                 k_nearest_neighbors: Optional[int] = None, fields: Optional[str] = None,
                 exhaustive: Optional[bool] = None, weight: Optional[float] = None,
                 min_similarity: Optional[float] = None, min_score: Optional[float] = None,
                 filter: Optional[str] = None, oversampling: Optional[float] = None,  # noqa: A002
                 effort: Optional[str] = None, nprobe: Optional[int] = None, query_rewrites: Optional[str] = None):
        if sum(x is not None for x in (vector, text, image_url, image_base64)) != 1:
            raise ValueError("a VectorQuery needs exactly one of vector, text, image_url or image_base64")
        if effort not in (None, "fast", "balanced", "accurate"):
            raise ValueError("effort must be fast | balanced | accurate")
        self.vector = list(vector) if vector is not None else None
        self.text, self.image_url, self.image_base64 = text, image_url, image_base64
        self.k_nearest_neighbors, self.fields, self.exhaustive = k_nearest_neighbors, fields, exhaustive
        self.weight, self.min_similarity, self.min_score = weight, min_similarity, min_score
        self.filter, self.oversampling = filter, oversampling
        self.effort, self.nprobe, self.query_rewrites = effort, nprobe, query_rewrites


class IndexingResult(_Result):
    """The outcome of writing or deleting one document."""

    def __init__(self, *, key: str, succeeded: bool, status_code: int, error_message: Optional[str] = None):
        self.key, self.succeeded, self.status_code, self.error_message = key, succeeded, status_code, error_message


class QueryAnswerResult(_Result):
    """One answer from search(..., query_answer="extractive").get_answers()."""

    def __init__(self, *, key: str, text: str, highlights: Optional[str] = None, score: Optional[float] = None):
        self.key, self.text, self.highlights, self.score = key, text, highlights, score


class QueryCaptionResult(_Result):
    """One entry of "@search.captions" in a result."""

    def __init__(self, *, text: str, highlights: Optional[str] = None):
        self.text, self.highlights = text, highlights


class IndexStatistics(_Result):
    """The number of documents, and the bytes that the source table and its vector index use."""

    def __init__(self, *, document_count: int, storage_size: int, vector_index_size: int = 0):
        self.document_count, self.storage_size = document_count, storage_size
        self.vector_index_size = vector_index_size


class AnalyzedToken(_Result):
    """One token from SearchIndexClient.analyze_text()."""

    def __init__(self, *, token: str, start_offset: int, end_offset: int, position: int):
        self.token, self.start_offset, self.end_offset, self.position = token, start_offset, end_offset, position


class IndexBuildResult(_Result):
    """The outcome of SearchIndexClient.build_index().

    status                 "success" or "failed"; after "failed" the index still serves its previous documents
    row_count              source rows read; document_count: documents written (chunks count one each)
    failed_count, errors   rows that could not be prepared, with the first 100 messages
    embeddings_created / embeddings_reused
    vector_index           what happened to the approximate vector index"""

    def __init__(self, *, status: str, row_count: int = 0, document_count: int = 0, failed_count: int = 0,
                 errors: Sequence[dict] = (), warnings: Sequence[str] = (), embeddings_created: int = 0,
                 embeddings_reused: int = 0, vector_index: Optional[Dict[str, Any]] = None,
                 start_time: Optional[str] = None, end_time: Optional[str] = None):
        self.status, self.row_count, self.document_count = status, row_count, document_count
        self.failed_count, self.errors, self.warnings = failed_count, list(errors), list(warnings)
        self.embeddings_created, self.embeddings_reused = embeddings_created, embeddings_reused
        self.vector_index, self.start_time, self.end_time = vector_index, start_time, end_time


__all__ = ["VectorQuery", "IndexingResult", "QueryAnswerResult", "QueryCaptionResult", "IndexStatistics",
           "AnalyzedToken", "IndexBuildResult"]
