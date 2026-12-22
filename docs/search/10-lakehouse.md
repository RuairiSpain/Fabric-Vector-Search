# 10. Lakehouse

The clients read an Eventhouse. When the documents live in a Lakehouse there are four choices:

| Choice | Latency | Use it for |
|---|---|---|
| **Index in an Eventhouse** with a `lakehouseTable` data source ([guide 2](02-indexes-and-ingestion.md)) | tens to hundreds of ms | apps and agents |
| **Spark engine** | seconds: every search is a Spark job | notebooks and batch work without an Eventhouse |
| **In memory** with `SearchClient.from_documents` or `VectorIndexManager` | milliseconds | up to a few million rows in one process |
| **Accelerated OneLake shortcut** in an Eventhouse | as an Eventhouse | large tables that should not be copied; not tested live |

## Spark engine

The same `SearchClient` over a vector index that `VectorIndexManager` keeps next to a Delta table:

```python
from fabric_search import SearchClient
from fabric_search.indexes import SearchableField, SearchIndex, SimpleField, VectorField, VectorSearchProfile
from fabric_search.indexing import IndexConfig, KeywordIndex, SparkEngine, SparkLakehouseStore, VectorIndexManager

store = SparkLakehouseStore(spark, "docs", "id", "vector")
manager = VectorIndexManager(store, IndexConfig())
manager.full_index()                                # once; then manager.maintain() on a schedule

index = SearchIndex(name="docs", vector_profiles=[VectorSearchProfile()], fields=[
    SimpleField(name="id", type="Edm.String", key=True),
    SearchableField(name="content"),
    SimpleField(name="category", type="Edm.String", filterable=True),
    VectorField(name="vector", dimensions=1536)])

keywords = KeywordIndex(spark, store, index)
keywords.refresh()                                  # term tables for keyword search

client = SearchClient(None, "docs", engine=SparkEngine(store, index, keywords), index_definition=index)
client.search("refund policy", vector_queries=[...], filter="category eq 'billing'")
```

Vector, keyword and hybrid search, OData filters, sorting, paging, counts, permission fields and reranking work.
Keyword queries take words, phrases, `+`, `-` and boosts. These raise `FeatureNotSupportedError`: facets, suggestions,
prefix, fuzzy, wildcard and regular expression terms, terms with a field name (`title:hotel`), `search_fields` with a part
of the text fields, scoring profile text weights, vector compression, encryption, and writing documents.
`fabric_search.aio` and `KnowledgeBaseClient(search_client_factory=...)` accept the client too.

Spark reads the tables with the identity of the notebook. Permission fields are applied by the SDK only, so anyone who
can open the notebook can also read the table directly.

## Without Spark

`DeltaLakehouseStore` builds and searches the same kind of index with delta-rs and DuckDB in a Fabric Python notebook,
and can store int8 or binary codes to save space. It is read-only until you supply a lock between writers. See the
[Lakehouse quick start](../04-quickstart-lakehouse.md#without-spark).

## Accelerated shortcut

An Eventhouse can query Delta tables through OneLake shortcuts with query acceleration. Create shortcuts for the source
table and the index tables of the active version, and expose them with KQL functions under the names the SDK reads:
`<table>_VecIndex_v<n>`, `<table>_VecCentroids_v<n>` and `<table>_VecState`. The mapping of vector columns has not been
tested on a live tenant; compare results with an exact search first.
