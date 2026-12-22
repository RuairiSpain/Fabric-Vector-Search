"""Index the files of a Lakehouse folder: extract the text, classify it with your own function, split and embed it.

Run it in a Fabric notebook. Replace the names in capitals."""
from fabric_search.identity import FabricNotebookCredential, trust_kusto_hosts
from fabric_search.indexes import (AzureOpenAIEmbeddingSkill, AzureOpenAIVectorizer, DataSource, FieldMapping,
                                   SearchableField, SearchDefaults, SearchIndex, SearchIndexClient,
                                   SemanticConfiguration, SimpleField, SplitSkill, VectorField, VectorSearchProfile,
                                   skill)

HOST = "EVENTHOUSE.kusto.fabric.microsoft.com"
AOAI = "https://RESOURCE.openai.azure.com"
trust_kusto_hosts(HOST)


@skill(outputs=["category"])
def classify(record):
    """Any Python: a rule, a model, a call to a service. It runs once per file."""
    return {"category": "travel" if "flight" in record["content"].lower() else "general"}


index = SearchIndex(
    name="policies",
    fields=[SimpleField(name="id", type="Edm.String", key=True),
            SimpleField(name="file", type="Edm.String", filterable=True),
            SimpleField(name="url", type="Edm.String"),
            SearchableField(name="title"),
            SearchableField(name="content"),
            SimpleField(name="category", type="Edm.String", filterable=True, facetable=True),
            VectorField(name="content_vector", dimensions=1024)],
    vector_profiles=[VectorSearchProfile(vectorizer=AzureOpenAIVectorizer(
        endpoint=AOAI, deployment="text-embedding-3-large", dimensions=1024))],
    semantic_configurations=[SemanticConfiguration(title_field="title", content_fields=["content"])],
    search_defaults=SearchDefaults(mode="hybrid", top=10, group_by="file"),
    data_source=DataSource(
        kind="oneLakeFiles", workspace="WORKSPACE", lakehouse="LAKEHOUSE", path="policies",
        field_mappings=[FieldMapping(source="metadata_storage_path", target="id", function="base64Encode"),
                        FieldMapping(source="metadata_storage_path", target="url"),
                        FieldMapping(source="metadata_storage_name", target="title")],
        skills=[classify,
                SplitSkill(source="content", max_length=2000, overlap=200),
                AzureOpenAIEmbeddingSkill(source="content", target="content_vector", endpoint=AOAI,
                                          deployment="text-embedding-3-large", dimensions=1024)],
        parent_key_field="file"))

indexes = SearchIndexClient(f"https://{HOST}", FabricNotebookCredential(), database="VectorsDB")
indexes.create_or_update_index(index)
result = indexes.build_index("policies", skills=[classify])
print(result.status, result.row_count, "files,", result.document_count, "chunks")
for message in [*result.errors, *result.warnings]:
    print(message)
