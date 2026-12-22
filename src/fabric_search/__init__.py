"""Search for Microsoft Fabric: vector, keyword and hybrid search over an Eventhouse.

fabric_search                  SearchClient searches an index and adds or deletes documents
fabric_search.indexes          SearchIndexClient creates, builds and secures indexes
fabric_search.knowledgebases   KnowledgeBaseClient retrieves passages and answers for agents
fabric_search.aio              the same clients with async methods
fabric_search.indexing         trains vector indexes over Lakehouse and Eventhouse tables (NumPy, Spark)
fabric_search.identity         credentials

The clients need only the Python standard library, plus azure-identity for credentials."""
from ._search_client import SearchClient, SearchItemPaged
from ._setup import check_environment, load_env_file
from ._version import VERSION as __version__
from .exceptions import (ClientAuthenticationError, FeatureNotSupportedError, HttpResponseError,
                         RequestEntityTooLargeError, ResourceExistsError, ResourceNotFoundError, ServiceRequestError)
from .models import (AnalyzedToken, IndexBuildResult, IndexingResult, IndexStatistics, QueryAnswerResult,
                     QueryCaptionResult, VectorQuery, odata)

__all__ = ["SearchClient", "SearchItemPaged", "VectorQuery", "odata", "IndexingResult", "IndexBuildResult", "IndexStatistics",
           "AnalyzedToken", "QueryAnswerResult", "QueryCaptionResult", "check_environment", "load_env_file",
           "HttpResponseError", "ResourceNotFoundError", "ResourceExistsError", "ClientAuthenticationError",
           "ServiceRequestError", "RequestEntityTooLargeError", "FeatureNotSupportedError", "__version__"]
