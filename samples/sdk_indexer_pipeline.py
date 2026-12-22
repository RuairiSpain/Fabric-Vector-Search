"""SDK indexer pipeline: OneLake Files -> chunking + embeddings -> chunk index, incremental.
Set FABRIC_VECSEARCH_ENABLE_PREVIEW=1 before constructing the client. Provide
`local_search_client_factory` in trusted startup code: it must resolve the requested
index name to a live SearchClient backed by the matching LocalEngine, not a remote engine.
Keep the same target instance and serialize writers throughout checkpointed runs.

Requires: an Eventhouse registry database, the local "chunks" index, an Azure OpenAI
embedding deployment and identity permissions for OneLake and the model. Direct
Eventhouse and hosted document targets are refused even with opt-in."""
from fabric_search.identity import FabricNotebookCredential, trust_kusto_hosts
from fabric_search.indexes import SearchIndexerClient
from fabric_search.indexes.models import (AzureOpenAIEmbeddingSkill, FieldMapping, InputFieldMappingEntry,
                                          OutputFieldMappingEntry, SearchIndexer, SearchIndexerDataContainer,
                                          SearchIndexerDataSourceConnection, SearchIndexerIndexProjection,
                                          SearchIndexerIndexProjectionSelector, SearchIndexerSkillset, SplitSkill)

EVENTHOUSE = "https://<eventhouse-id>.<region>.kusto.fabric.microsoft.com"   # placeholder
DATABASE = "VectorsDB"
WORKSPACE_ID, LAKEHOUSE_ID = "<workspace guid>", "<lakehouse guid>"            # placeholders
AOAI = "https://<resource>.openai.azure.com"                                   # placeholder

cred = FabricNotebookCredential()          # the notebook identity; ManagedIdentityCredential() in Azure
trust_kusto_hosts("<approved-id>.<region>.kusto.fabric.microsoft.com")   # operator-approved, not derived from EVENTHOUSE
ixc = SearchIndexerClient(EVENTHOUSE, cred, database=DATABASE,
                          fabric_search_client_factory=local_search_client_factory)
ixc.create_or_update_data_source_connection(SearchIndexerDataSourceConnection(
    name="policies", type="onelake", connection_string=f"workspace={WORKSPACE_ID};item={LAKEHOUSE_ID}",
    container=SearchIndexerDataContainer(name="policies")))
ixc.create_or_update_skillset(SearchIndexerSkillset(
    name="chunk-embed",
    skills=[SplitSkill(inputs=[InputFieldMappingEntry(name="text", source="/document/content")],
                       outputs=[OutputFieldMappingEntry(name="textItems", target_name="pages")],
                       maximum_page_length=2000, page_overlap_length=200),
            AzureOpenAIEmbeddingSkill(context="/document/pages/*", resource_url=AOAI,
                                      deployment_name="text-embedding-3-large", dimensions=1024,
                                      inputs=[InputFieldMappingEntry(name="text", source="/document/pages/*")],
                                      outputs=[OutputFieldMappingEntry(name="embedding", target_name="vector")])],
    index_projection=SearchIndexerIndexProjection(selectors=[SearchIndexerIndexProjectionSelector(
        target_index_name="chunks", parent_key_field_name="parent_id", source_context="/document/pages/*",
        mappings=[InputFieldMappingEntry(name="chunk", source="/document/pages/*"),
                  InputFieldMappingEntry(name="vector", source="/document/pages/*/vector"),
                  InputFieldMappingEntry(name="title", source="/document/metadata_storage_name"),
                  InputFieldMappingEntry(name="url", source="/document/metadata_storage_path")])])))
ixc.create_or_update_indexer(SearchIndexer(name="policies-ix", target_index_name="chunks", data_source_name="policies",
                                           skillset_name="chunk-embed"))
ixc.run_indexer("policies-ix")                      # incremental: only new or changed files are processed
status = ixc.get_indexer_status("policies-ix").last_result
print(status.status, status.item_count, "items,", status.failed_item_count, "failed")
for w in status.warnings[:10]:
    print("warning:", w)
