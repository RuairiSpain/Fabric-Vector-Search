"""Experimental Eventhouse query with text embedding and semantic ranking.

Run with appropriate Azure identity and approved hosts:
    FABRIC_VECSEARCH_ENABLE_PREVIEW=1 python samples/sdk_quickstart.py
"""
import os

from azure.identity import DefaultAzureCredential

from fabric_search import SearchClient
from fabric_search.identity import trust_kusto_hosts
from fabric_search.indexes import SearchIndexClient
from fabric_search.indexes.models import (AzureOpenAIVectorizer, AzureOpenAIVectorizerParameters,
                                          FabricRerankerParameters, HnswAlgorithmConfiguration, SearchableField,
                                          SearchField, SearchFieldDataType, SearchIndex, SemanticConfiguration,
                                          SemanticField, SemanticPrioritizedFields, SemanticSearch, SimpleField,
                                          VectorSearch, VectorSearchProfile)
from fabric_search.models import VectorizableTextQuery

ENDPOINT = os.environ["EVENTHOUSE_QUERY_URI"]          # https://<id>.<region>.kusto.fabric.microsoft.com
# Set independently in operator code, not from ENDPOINT or a request.
trust_kusto_hosts("<approved-id>.<region>.kusto.fabric.microsoft.com")
DATABASE = os.environ.get("EVENTHOUSE_DATABASE", "VectorsDB")
AOAI = os.environ["AOAI_ENDPOINT"]                     # https://<resource>.openai.azure.com
cred = DefaultAzureCredential()

index = SearchIndex(
    name="docs",
    fields=[SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
            SearchableField(name="title"),
            SearchableField(name="content"),
            SimpleField(name="category", type=SearchFieldDataType.String, filterable=True),
            SearchField(name="contentVector", type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                        searchable=True, vector_search_dimensions=1536, vector_search_profile_name="vp")],
    vector_search=VectorSearch(
        profiles=[VectorSearchProfile(name="vp", algorithm_configuration_name="hnsw", vectorizer_name="aoai")],
        algorithms=[HnswAlgorithmConfiguration(name="hnsw")],           # mapped to e-means IVF, balanced effort
        vectorizers=[AzureOpenAIVectorizer(vectorizer_name="aoai", parameters=AzureOpenAIVectorizerParameters(
            resource_url=AOAI, deployment_name="text-embedding-3-small", model_name="text-embedding-3-small"))]),
    semantic_search=SemanticSearch(configurations=[SemanticConfiguration(
        name="sem", prioritized_fields=SemanticPrioritizedFields(title_field=SemanticField(field_name="title"),
                                                                 content_fields=[SemanticField(field_name="content")]),
        fabric_reranker=FabricRerankerParameters(resource_url=AOAI, deployment_name="gpt-4o-mini"))]))

SearchIndexClient(ENDPOINT, cred, database=DATABASE).create_or_update_index(index)

client = SearchClient(ENDPOINT, "docs", cred, database=DATABASE)
# Only for caller-certified fresh, unique IDs: client.upload_documents([...], fabric_assume_new=True)

results = client.search(
    "how do I rotate storage keys",
    vector_queries=[VectorizableTextQuery(text="how do I rotate storage keys", k_nearest_neighbors=50,
                                          fields="contentVector")],
    filter="category eq 'security'",
    query_type="semantic", semantic_configuration_name="sem",
    select=["id", "title"], top=10, include_total_count=True)
for r in results:
    print(f"{r['@search.reranker_score']!s:>5} {r['@search.score']:.4f} {r['title']}")
print("count:", results.get_count())
