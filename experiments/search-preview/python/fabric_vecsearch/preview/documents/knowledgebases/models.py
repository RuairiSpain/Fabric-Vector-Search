"""Agentic retrieval models (azure.search.documents.knowledgebases names, simplified).
Plain strings are accepted wherever the Azure SDK uses small wrapper classes."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..indexes.models import _Model
from ..models import _CaseInsensitiveEnum


class KnowledgeRetrievalOutputMode(_CaseInsensitiveEnum):
    EXTRACTIVE_DATA = "extractiveData"
    ANSWER_SYNTHESIS = "answerSynthesis"


class KnowledgeRetrievalReasoningEffortKind(_CaseInsensitiveEnum):
    MINIMAL = "minimal"
    LOW = "low"                               # LLM query planning
    MEDIUM = "medium"                         # planning + one follow-up round


class KnowledgeRetrievalMinimalReasoningEffort(_Model):
    def __init__(self):
        super().__init__(kind=KnowledgeRetrievalReasoningEffortKind.MINIMAL)


class KnowledgeRetrievalLowReasoningEffort(_Model):
    def __init__(self):
        super().__init__(kind=KnowledgeRetrievalReasoningEffortKind.LOW)


class KnowledgeRetrievalMediumReasoningEffort(_Model):
    def __init__(self):
        super().__init__(kind=KnowledgeRetrievalReasoningEffortKind.MEDIUM)


class SearchIndexFieldReference(_Model):
    def __init__(self, *, name: str):
        super().__init__(name=name)


class SearchIndexKnowledgeSourceParameters(_Model):
    def __init__(self, *, search_index_name: str, source_data_fields: Optional[List[Any]] = None,
                 search_fields: Optional[List[Any]] = None, semantic_configuration_name: Optional[str] = None):
        super().__init__(search_index_name=search_index_name, source_data_fields=source_data_fields or [],
                         search_fields=search_fields or [], semantic_configuration_name=semantic_configuration_name)


class SearchIndexKnowledgeSource(_Model):
    def __init__(self, *, name: str, search_index_parameters: SearchIndexKnowledgeSourceParameters,
                 description: Optional[str] = None):
        super().__init__(name=name, kind="searchIndex", search_index_parameters=search_index_parameters,
                         description=description)


class RemoteSharePointKnowledgeSourceParameters(_Model):
    """Queried live through Microsoft Graph search as the end user (needs query_source_authorization
    and on_behalf_of): results are already trimmed to what the user may see.
    filter_expression: KQL for Microsoft Search, e.g. 'Path:"https://contoso.sharepoint.com/sites/hr"'."""

    def __init__(self, *, filter_expression: Optional[str] = None, resource_metadata: Optional[List[str]] = None,
                 entity_types: Optional[List[str]] = None):
        super().__init__(filter_expression=filter_expression, resource_metadata=resource_metadata or [],
                         entity_types=entity_types or ["driveItem", "listItem"])


class RemoteSharePointKnowledgeSource(_Model):
    def __init__(self, *, name: str, remote_share_point_parameters: Optional[RemoteSharePointKnowledgeSourceParameters] = None,
                 description: Optional[str] = None):
        super().__init__(name=name, kind="remoteSharePoint",
                         remote_share_point_parameters=remote_share_point_parameters or RemoteSharePointKnowledgeSourceParameters(),
                         description=description)


class WebKnowledgeSourceParameters(_Model):
    """allowed_domains / blocked_domains filter the results of your web search callable
    (KnowledgeBaseRetrievalClient(fabric_web_search=fn); fn(query, top) -> [{url, title, content}])."""

    def __init__(self, *, allowed_domains: Optional[List[str]] = None, blocked_domains: Optional[List[str]] = None):
        super().__init__(allowed_domains=allowed_domains or [], blocked_domains=blocked_domains or [])


class WebKnowledgeSource(_Model):
    def __init__(self, *, name: str, web_parameters: Optional[WebKnowledgeSourceParameters] = None,
                 description: Optional[str] = None):
        super().__init__(name=name, kind="web", web_parameters=web_parameters or WebKnowledgeSourceParameters(),
                         description=description)


class KnowledgeSourceIngestionParameters(_Model):
    """Chunking and embedding for indexed sources (generates the skillset)."""

    def __init__(self, *, embedding_model: Any = None, chunk_size: int = 2000, chunk_overlap: int = 200,
                 vector_dimensions: int = 1536, disable_image_verbalization: bool = True):
        super().__init__(embedding_model=embedding_model, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                         vector_dimensions=vector_dimensions, disable_image_verbalization=disable_image_verbalization)


class IndexedOneLakeKnowledgeSourceParameters(_Model):
    def __init__(self, *, fabric_workspace_id: str, lakehouse_id: str, target_path: Optional[str] = None,
                 ingestion_parameters: Optional[KnowledgeSourceIngestionParameters] = None):
        super().__init__(fabric_workspace_id=fabric_workspace_id, lakehouse_id=lakehouse_id, target_path=target_path,
                         ingestion_parameters=ingestion_parameters or KnowledgeSourceIngestionParameters())


class IndexedOneLakeKnowledgeSource(_Model):
    def __init__(self, *, name: str, indexed_one_lake_parameters: IndexedOneLakeKnowledgeSourceParameters,
                 description: Optional[str] = None):
        super().__init__(name=name, kind="indexedOneLake", indexed_one_lake_parameters=indexed_one_lake_parameters,
                         description=description)


class AzureBlobKnowledgeSourceParameters(_Model):
    def __init__(self, *, connection_string: str, container_name: str, folder_path: Optional[str] = None,
                 ingestion_parameters: Optional[KnowledgeSourceIngestionParameters] = None):
        if "AccountKey=" in connection_string or "sig=" in connection_string:
            raise ValueError("use the account URL (https://<account>.blob.core.windows.net) with Entra ID, not keys")
        super().__init__(connection_string=connection_string, container_name=container_name, folder_path=folder_path,
                         ingestion_parameters=ingestion_parameters or KnowledgeSourceIngestionParameters())


class AzureBlobKnowledgeSource(_Model):
    def __init__(self, *, name: str, azure_blob_parameters: AzureBlobKnowledgeSourceParameters,
                 description: Optional[str] = None):
        super().__init__(name=name, kind="azureBlob", azure_blob_parameters=azure_blob_parameters,
                         description=description)


class KnowledgeBaseAzureOpenAIModel(_Model):
    """The chat model a knowledge base uses for planning and answer synthesis."""

    def __init__(self, *, azure_open_ai_parameters: Any):
        super().__init__(kind="azureOpenAI", azure_open_ai_parameters=azure_open_ai_parameters)


class KnowledgeSourceReference(_Model):
    def __init__(self, *, name: str):
        super().__init__(name=name)


class KnowledgeBase(_Model):
    def __init__(self, *, name: str, knowledge_sources: List[KnowledgeSourceReference],
                 retrieval_reasoning_effort: Any = None, output_mode: Any = None, models: Optional[list] = None,
                 description: Optional[str] = None, retrieval_instructions: Optional[str] = None,
                 answer_instructions: Optional[str] = None):
        super().__init__(name=name, knowledge_sources=knowledge_sources,
                         retrieval_reasoning_effort=retrieval_reasoning_effort, output_mode=output_mode,
                         models=models, description=description, retrieval_instructions=retrieval_instructions,
                         answer_instructions=answer_instructions)


class KnowledgeBaseMessageTextContent(_Model):
    def __init__(self, *, text: str):
        super().__init__(type="text", text=text)


class KnowledgeBaseMessage(_Model):
    def __init__(self, *, role: str, content: List[KnowledgeBaseMessageTextContent]):
        super().__init__(role=role, content=content)


class KnowledgeRetrievalSemanticIntent(_Model):
    def __init__(self, *, search: str):
        super().__init__(type="semantic", search=search)


class SearchIndexKnowledgeSourceParams(_Model):
    def __init__(self, *, knowledge_source_name: str, filter_add_on: Optional[str] = None,
                 include_references: bool = True, include_reference_source_data: bool = True,
                 always_query_source: Optional[bool] = None, reranker_threshold: Optional[float] = None):
        super().__init__(knowledge_source_name=knowledge_source_name, filter_add_on=filter_add_on,
                         include_references=include_references, include_reference_source_data=include_reference_source_data,
                         always_query_source=always_query_source, reranker_threshold=reranker_threshold)


class KnowledgeBaseRetrievalRequest(_Model):
    def __init__(self, *, messages: Optional[List[KnowledgeBaseMessage]] = None,
                 intents: Optional[List[KnowledgeRetrievalSemanticIntent]] = None,
                 retrieval_reasoning_effort: Any = None, output_mode: Any = None,
                 knowledge_source_params: Optional[List[SearchIndexKnowledgeSourceParams]] = None,
                 max_output_size: Optional[int] = None, max_runtime_in_seconds: Optional[int] = None,
                 include_activity: Optional[bool] = None):
        super().__init__(messages=messages, intents=intents, retrieval_reasoning_effort=retrieval_reasoning_effort,
                         output_mode=output_mode, knowledge_source_params=knowledge_source_params,
                         max_output_size=max_output_size, max_runtime_in_seconds=max_runtime_in_seconds,
                         include_activity=include_activity)


class KnowledgeBaseSearchIndexReference(_Model):
    def __init__(self, *, id: str, activity_source: int, doc_key: str, reranker_score: Optional[float] = None,  # noqa: A002
                 source_data: Optional[Dict[str, Any]] = None, score: Optional[float] = None):
        super().__init__(id=id, type="searchIndex", activity_source=activity_source, doc_key=doc_key,
                         reranker_score=reranker_score, source_data=source_data, score=score)


class KnowledgeBaseRemoteSharePointReference(_Model):
    def __init__(self, *, id: str, activity_source: int, web_url: str, title: Optional[str] = None,  # noqa: A002
                 source_data: Optional[Dict[str, Any]] = None, score: Optional[float] = None):
        super().__init__(id=id, type="remoteSharePoint", activity_source=activity_source, web_url=web_url, title=title,
                         source_data=source_data, score=score)


class KnowledgeBaseWebReference(_Model):
    def __init__(self, *, id: str, activity_source: int, url: str, title: Optional[str] = None,  # noqa: A002
                 source_data: Optional[Dict[str, Any]] = None, score: Optional[float] = None):
        super().__init__(id=id, type="web", activity_source=activity_source, url=url, title=title,
                         source_data=source_data, score=score)


class KnowledgeBaseActivityRecord(_Model):
    def __init__(self, *, id: int, type: str, elapsed_ms: Optional[float] = None, **kw):  # noqa: A002
        super().__init__(id=id, type=type, elapsed_ms=elapsed_ms, **kw)


class KnowledgeBaseRetrievalResponse(_Model):
    def __init__(self, *, response: List[KnowledgeBaseMessage], activity: List[KnowledgeBaseActivityRecord],
                 references: List[KnowledgeBaseSearchIndexReference]):
        super().__init__(response=response, activity=activity, references=references)
