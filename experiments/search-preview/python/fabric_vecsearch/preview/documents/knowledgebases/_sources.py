"""Non-index knowledge sources (tier 3).

indexedOneLake / azureBlob   generate an index + data source + skillset (chunking, embeddings,
                             index projections) + indexer; retrieval then searches that index.
remoteSharePoint             live Microsoft Graph search as the end user (results already
                             trimmed by SharePoint permissions).
web                          your web search callable (no keys or vendor API baked in).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

GRAPH_SEARCH = "https://graph.microsoft.com/v1.0/search/query"
GRAPH_SCOPE = "https://graph.microsoft.com/.default"


def generated_names(ks_name: str) -> Dict[str, str]:
    return {"index": f"{ks_name}-index", "data_source": f"{ks_name}-datasource", "skillset": f"{ks_name}-skillset",
            "indexer": f"{ks_name}-indexer"}


def _embedding_params(ip):
    m = ip.embedding_model
    p = getattr(m, "azure_open_ai_parameters", None) or m
    if p is None or not getattr(p, "resource_url", None):
        raise ValueError("indexed knowledge sources need ingestion_parameters.embedding_model "
                         "(KnowledgeBaseAzureOpenAIModel or AzureOpenAIVectorizerParameters)")
    return p


def generate_ingestion(ks) -> Dict[str, Any]:
    from ..indexes.models import (AzureOpenAIEmbeddingSkill, AzureOpenAIVectorizer, AzureOpenAIVectorizerParameters,
                                  HnswAlgorithmConfiguration, InputFieldMappingEntry, OutputFieldMappingEntry,
                                  SearchField, SearchIndex, SearchIndexer, SearchIndexerDataContainer,
                                  SearchIndexerDataSourceConnection, SearchIndexerIndexProjection,
                                  SearchIndexerIndexProjectionSelector, SearchIndexerSkillset, SearchableField,
                                  SemanticConfiguration, SemanticField, SemanticPrioritizedFields, SemanticSearch,
                                  SimpleField, SplitSkill, VectorSearch, VectorSearchProfile)
    n = generated_names(ks.name)
    if ks.kind == "indexedOneLake":
        p = ks.indexed_one_lake_parameters
        ds = SearchIndexerDataSourceConnection(
            name=n["data_source"], type="onelake",
            connection_string=f"workspace={p.fabric_workspace_id};item={p.lakehouse_id}",
            container=SearchIndexerDataContainer(name=p.target_path or ""))
    else:
        p = ks.azure_blob_parameters
        ds = SearchIndexerDataSourceConnection(
            name=n["data_source"], type="azureblob", connection_string=p.connection_string,
            container=SearchIndexerDataContainer(name=p.container_name, query=p.folder_path))
    ip = p.ingestion_parameters
    ep = _embedding_params(ip)
    dims = int(getattr(ep, "dimensions", None) or ip.vector_dimensions)
    index = SearchIndex(
        name=n["index"],
        fields=[SimpleField(name="uid", type="Edm.String", key=True, filterable=True),
                SimpleField(name="parent_id", type="Edm.String", filterable=True),
                SearchableField(name="title"), SearchableField(name="chunk", analyzer_name="en.lucene"),
                SimpleField(name="url", type="Edm.String"),
                SearchField(name="snippet_vector", type="Collection(Edm.Single)", vector_search_dimensions=dims,
                            vector_search_profile_name="ks-profile", searchable=True)],
        vector_search=VectorSearch(
            profiles=[VectorSearchProfile(name="ks-profile", algorithm_configuration_name="ks-hnsw",
                                          vectorizer_name="ks-vectorizer")],
            algorithms=[HnswAlgorithmConfiguration(name="ks-hnsw")],
            vectorizers=[AzureOpenAIVectorizer(vectorizer_name="ks-vectorizer", parameters=AzureOpenAIVectorizerParameters(
                resource_url=ep.resource_url, deployment_name=ep.deployment_name, model_name=getattr(ep, "model_name", None),
                dimensions=getattr(ep, "dimensions", None)))]),
        semantic_search=SemanticSearch(configurations=[SemanticConfiguration(
            name="ks-semantic", prioritized_fields=SemanticPrioritizedFields(
                title_field=SemanticField(field_name="title"), content_fields=[SemanticField(field_name="chunk")]))]))
    skillset = SearchIndexerSkillset(
        name=n["skillset"],
        skills=[SplitSkill(inputs=[InputFieldMappingEntry(name="text", source="/document/content")],
                           outputs=[OutputFieldMappingEntry(name="textItems", target_name="pages")],
                           maximum_page_length=ip.chunk_size, page_overlap_length=ip.chunk_overlap),
                AzureOpenAIEmbeddingSkill(context="/document/pages/*",
                                          inputs=[InputFieldMappingEntry(name="text", source="/document/pages/*")],
                                          outputs=[OutputFieldMappingEntry(name="embedding", target_name="vector")],
                                          resource_url=ep.resource_url, deployment_name=ep.deployment_name,
                                          model_name=getattr(ep, "model_name", None),
                                          dimensions=getattr(ep, "dimensions", None))],
        index_projection=SearchIndexerIndexProjection(selectors=[SearchIndexerIndexProjectionSelector(
            target_index_name=n["index"], parent_key_field_name="parent_id", source_context="/document/pages/*",
            mappings=[InputFieldMappingEntry(name="chunk", source="/document/pages/*"),
                      InputFieldMappingEntry(name="snippet_vector", source="/document/pages/*/vector"),
                      InputFieldMappingEntry(name="title", source="/document/metadata_storage_name"),
                      InputFieldMappingEntry(name="url", source="/document/metadata_storage_path")])]))
    indexer = SearchIndexer(name=n["indexer"], target_index_name=n["index"], data_source_name=n["data_source"],
                            skillset_name=n["skillset"])
    return {"index": index, "data_source": ds, "skillset": skillset, "indexer": indexer}


def sharepoint_search(http, user_credential, query: str, params, top: int = 10) -> List[Dict[str, Any]]:
    """Microsoft Graph search (driveItem / listItem) with the user's delegated token."""
    from ..credentials import auth_headers
    if user_credential is None:
        raise ValueError("remoteSharePoint knowledge sources search as the user: pass query_source_authorization "
                         "and configure on_behalf_of on the KnowledgeBaseRetrievalClient")
    q = query + (f" {params.filter_expression}" if params.filter_expression else "")
    req = {"entityTypes": params.entity_types or ["driveItem", "listItem"], "query": {"queryString": q},
           "from": 0, "size": int(top)}
    if params.resource_metadata:
        req["fields"] = list(params.resource_metadata)
    r = http.send("POST", GRAPH_SEARCH, auth_headers(user_credential, GRAPH_SCOPE), json_body={"requests": [req]}).json()
    out = []
    for cont in (r.get("value") or [{}])[0].get("hitsContainers", []):
        for h in cont.get("hits", []):
            res = h.get("resource") or {}
            out.append({"id": h.get("hitId"), "rank": h.get("rank"), "title": res.get("name") or res.get("title"),
                        "url": res.get("webUrl"), "snippet": h.get("summary"),
                        **{k: (res.get("listItem") or {}).get("fields", {}).get(k) for k in (params.resource_metadata or [])}})
    return out


def web_search(fn: Optional[Callable], query: str, params, top: int = 10) -> List[Dict[str, Any]]:
    if fn is None:
        raise ValueError("web knowledge sources need fabric_web_search=fn on the KnowledgeBaseRetrievalClient "
                         "(fn(query, top) -> [{'url', 'title', 'content'}])")
    allowed = [d.lower() for d in (params.allowed_domains or [])]
    blocked = [d.lower() for d in (params.blocked_domains or [])]
    out = []
    for item in fn(query, top) or []:
        host = urlsplit(item.get("url", "")).netloc.lower()
        if allowed and not any(host == d or host.endswith("." + d) for d in allowed):
            continue
        if any(host == d or host.endswith("." + d) for d in blocked):
            continue
        out.append(item)
    return out[:top]
