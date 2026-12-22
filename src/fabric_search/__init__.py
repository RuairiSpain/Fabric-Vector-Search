"""Vector, keyword and hybrid search on Microsoft Fabric.

    from azure.identity import ManagedIdentityCredential
    from fabric_search import SearchClient
    from fabric_search.identity import trust_kusto_hosts
    from fabric_search.models import VectorizedQuery

    trust_kusto_hosts("<eventhouse>.kusto.fabric.microsoft.com")   # in trusted startup code
    client = SearchClient("https://<eventhouse>.kusto.fabric.microsoft.com", "docs",
                          ManagedIdentityCredential(), database="VectorsDB")
    for r in client.search("reset my password", filter="category eq 'it'", top=10):
        print(r["@search.score"], r["title"])

The clients need only the Python standard library; azure-identity (credentials), cryptography
(field encryption), pandas and NumPy (LocalEngine and indexing) are optional.
"""
from .exceptions import (ClientAuthenticationError, HttpResponseError, FeatureNotSupportedError,
                         RequestEntityTooLargeError, ResourceExistsError, ResourceNotFoundError, ServiceRequestError)
from ._search_client import IndexDocumentsBatch, SearchClient, SearchItemPaged

from ._version import VERSION as __version__


def __getattr__(name):
    if name in ("FeatureReranker", "OnnxCrossEncoder", "CascadeReranker", "CachedReranker"):
        from ._query import rerank as _rerank
        return getattr(_rerank, name)
    if name in ("LocalEngine", "EventhouseEngine"):
        from ._engines import engine as _engine
        return getattr(_engine, name)
    raise AttributeError(name)


__all__ = ["SearchClient", "SearchItemPaged", "IndexDocumentsBatch",
           "HttpResponseError", "ResourceNotFoundError", "ResourceExistsError", "ClientAuthenticationError",
           "ServiceRequestError", "RequestEntityTooLargeError", "FeatureNotSupportedError",
           "LocalEngine", "EventhouseEngine", "__version__",
           "FeatureReranker", "OnnxCrossEncoder", "CascadeReranker", "CachedReranker"]
