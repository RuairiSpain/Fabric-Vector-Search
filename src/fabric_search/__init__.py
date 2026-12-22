"""fabric_search - PREVIEW client SDK with the Azure AI Search SDK's names.

To switch from Azure AI Search, change the import and configure the approved Fabric endpoint:

    # from azure.search.documents import SearchClient
    # from azure.search.documents.models import VectorizedQuery
    from fabric_search import SearchClient
    from fabric_search.identity import trust_kusto_hosts
    from fabric_search.models import VectorizedQuery
    from azure.identity import ManagedIdentityCredential

    trust_kusto_hosts("<approved-eventhouse>.kusto.fabric.microsoft.com")  # trusted startup code
    client = SearchClient("https://<eventhouse>.kusto.fabric.microsoft.com", "docs",
                          ManagedIdentityCredential(), database="VectorsDB")
    results = client.search("reset my password",
                            vector_queries=[VectorizedQuery(vector=query_embedding, k_nearest_neighbors=50,
                                                            fields="contentVector")],
                            filter="category eq 'it'", select=["id", "title", "content"], top=10)
    for r in results:
        print(r["@search.score"], r["title"])

Modules mirror azure.search.documents:  .models  .indexes  .indexes.models  .aio
.knowledgebases (agentic retrieval). See docs/12 for implemented features and backend limits.
Experimental operations require FABRIC_VECSEARCH_ENABLE_PREVIEW=1 at client/app startup; backend
and security restrictions still apply. PREVIEW_FEATURE_TIERS is implementation history.
Standard library only at runtime; azure-identity (credentials) and cryptography (CMK) are
optional; pandas and NumPy are only needed for LocalEngine and the reference server.
"""
from .exceptions import (ClientAuthenticationError, HttpResponseError, PreviewFeatureNotAvailable,
                         RequestEntityTooLargeError, ResourceExistsError, ResourceNotFoundError, ServiceRequestError)
from ._search_client import IndexDocumentsBatch, SearchClient, SearchIndexingBufferedSender, SearchItemPaged
from ._features import FEATURE_AVAILABILITY as SDK_FEATURE_AVAILABILITY
from ._features import FEATURE_AVAILABILITY_BY_BACKEND as SDK_FEATURE_AVAILABILITY_BY_BACKEND
from ._features import FEATURES as PREVIEW_FEATURE_TIERS

from ._version import VERSION as __version__


class ApiVersion:
    """Accepted for compatibility; the Fabric engines are versioned by the package."""
    V2024_07_01 = "2024-07-01"
    V2025_09_01 = "2025-09-01"


def __getattr__(name):
    if name in ("FeatureReranker", "OnnxCrossEncoder", "CascadeReranker", "CachedReranker"):
        from ._query import rerank as _rerank
        return getattr(_rerank, name)
    if name in ("LocalEngine", "EventhouseEngine", "EndpointEngine"):
        from ._engines import engine as _engine
        return getattr(_engine, name)
    raise AttributeError(name)


__all__ = ["SearchClient", "SearchItemPaged", "IndexDocumentsBatch", "SearchIndexingBufferedSender", "ApiVersion",
           "HttpResponseError", "ResourceNotFoundError", "ResourceExistsError", "ClientAuthenticationError",
           "ServiceRequestError", "RequestEntityTooLargeError", "PreviewFeatureNotAvailable", "PREVIEW_FEATURE_TIERS",
           "SDK_FEATURE_AVAILABILITY", "SDK_FEATURE_AVAILABILITY_BY_BACKEND",
           "LocalEngine", "EventhouseEngine", "EndpointEngine",
           "FeatureReranker", "OnnxCrossEncoder", "CascadeReranker", "CachedReranker"]
