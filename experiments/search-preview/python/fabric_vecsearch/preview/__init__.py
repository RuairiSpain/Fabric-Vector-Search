"""fabric_vecsearch.preview - PREVIEW search features for the Fabric e-means vector index.

Tier 1 parity with Azure AI Search / Foundry IQ query features:

    filters       metadata filters (OData subset or builder) with preFilter / postFilter /
                  strictPostFilter modes and adaptive nprobe for selective filters
    thresholds    per-vector-query min_score, final min_score, min_reranker_score
    paging        top / skip / select / include_total_count
    hybrid        BM25 keyword search fused with vector search by weighted RRF (k=60)
    vectorizers   query text -> vector with the model saved in the profile
    rerankers     optional second stage over the top 50 (cross-encoder, LLM 0-4, or your own)

Preview: the API may change in any release. Pin the exact version.
"""
import importlib as _importlib
import warnings as _warnings

# Lazy exports (PEP 562): importing a light subpackage such as
# fabric_vecsearch.preview.documents (the client SDK) does not load pandas, NumPy
# or the root index package. Each name is imported on first use.
_EXPORTS = {
    "SearchClient": ".client",
    "FilterError": ".filters", "field": ".filters", "parse_filter": ".filters",
    "rrf": ".fusion",
    "FilterTuning": ".profile", "SearchProfile": ".profile",
    "FILTER_MODES": ".request", "SearchRequest": ".request", "SearchResults": ".request", "VectorQuery": ".request",
    "AzureOpenAIChatReranker": ".rerankers", "CallableReranker": ".rerankers",
    "CrossEncoderReranker": ".rerankers", "Reranker": ".rerankers",
    "BM25Params": ".text", "tokenize": ".text",
    "AzureOpenAIVectorizer": ".vectorizers", "CallableVectorizer": ".vectorizers",
    "HashingVectorizer": ".vectorizers", "Vectorizer": ".vectorizers", "VectorizerError": ".vectorizers",
    "VectorizerSpec": ".vectorizers", "fabric_token_provider": ".vectorizers",
    "MemoryBackend": ".backends", "SearchBackend": ".backends",
    "LakehouseSearchBackend": ".backends", "KeywordIndex": ".backends", "EventhouseSearchBackend": ".backends",
    "SearchTable": ".simple",
}


class PreviewWarning(UserWarning):
    """Emitted once on import: this API is a preview."""


_warnings.warn("fabric_vecsearch.preview is a preview API and may change between releases.",
               PreviewWarning, stacklevel=2)


def __getattr__(name):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(name)
    value = getattr(_importlib.import_module(mod, __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "SearchClient", "SearchRequest", "SearchResults", "VectorQuery", "FILTER_MODES",
    "SearchProfile", "FilterTuning", "field", "parse_filter", "FilterError", "rrf",
    "Vectorizer", "VectorizerSpec", "VectorizerError", "AzureOpenAIVectorizer", "CallableVectorizer",
    "HashingVectorizer", "fabric_token_provider", "Reranker", "CallableReranker", "CrossEncoderReranker",
    "AzureOpenAIChatReranker", "BM25Params", "tokenize", "MemoryBackend", "SearchBackend",
    "LakehouseSearchBackend", "KeywordIndex", "EventhouseSearchBackend", "PreviewWarning", "SearchTable",
]
