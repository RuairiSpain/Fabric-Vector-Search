# Fabric Vector Search

Search your Fabric data with one Python package. `fabric-search` provides vector, keyword and hybrid search over
Eventhouse indexes, with Lakehouse indexing options and an in-process engine for small datasets and tests.

The clients talk directly to Eventhouse. There is no search server to deploy. The package is in beta and has not yet
been tested against a live Fabric workspace; use the [guides](README.md) and validate in a separate workspace.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Your data"]
        LT["Lakehouse Delta table"]
        ET["Eventhouse table"]
        FS["Files or inline records"]
    end
    subgraph Build["Index build"]
        READ["Source reader"]
        SKILL["Python skills, chunking"]
        EMBED["Embedding and reuse cache"]
        STAGE["New staging index"]
        SWAP["Guarded table swap"]
        READ --> SKILL --> EMBED --> STAGE --> SWAP
    end
    LT --> READ
    ET --> READ
    FS --> READ
    SWAP --> EH["Eventhouse index and registry"]
    EH --> SEARCH["SearchClient"]
    SEARCH --> Q["Keyword, vector or hybrid query"]
    SEARCH --> R["Ranked results"]
    Q --> SEARCH
```

```mermaid
flowchart TB
    SDK["Public SDK: SearchClient / SearchIndexClient"]
    PLAN["Query planning: filters, text analysis, vector legs"]
    POLICY["Identity and policy checks"]
    ENGINE["Engine: Eventhouse / Spark / in-process"]
    DATA["Documents, vector index and source tables"]
    SDK --> PLAN --> POLICY --> ENGINE --> DATA
    DATA --> ENGINE --> SDK
```

## Create an index

Define the searchable fields and vector field. `create_index` saves the definition; `build_index` reads the configured
source, applies skills, embeds changed text and publishes the documents.

```python
from azure.identity import DefaultAzureCredential
from fabric_search.identity import trust_kusto_hosts
from fabric_search.indexes import (
    AzureOpenAIEmbeddingSkill, AzureOpenAIVectorizer, DataSource, SearchIndex,
    SearchIndexClient, SearchableField, SimpleField, VectorField, VectorSearchProfile,
)

eventhouse = "https://my-cluster.kusto.fabric.microsoft.com"
trust_kusto_hosts("my-cluster.kusto.fabric.microsoft.com")
indexes = SearchIndexClient(eventhouse, DefaultAzureCredential(), database="SearchDB")

index = SearchIndex(
    name="articles",
    fields=[
        SimpleField(name="id", type="Edm.String", key=True),
        SearchableField(name="title"),
        SearchableField(name="content"),
        SimpleField(name="category", type="Edm.String", filterable=True),
        VectorField(name="content_vector", dimensions=1536),
    ],
    vector_profiles=[VectorSearchProfile(vectorizer=AzureOpenAIVectorizer(
        endpoint="https://my-openai.openai.azure.com",
        deployment="text-embedding-3-small",
        dimensions=1536,
    ))],
    data_source=DataSource(
        kind="lakehouseTable", workspace="Support", lakehouse="Knowledge",
        table="articles",
        skills=[AzureOpenAIEmbeddingSkill(
            source="content", target="content_vector",
            endpoint="https://my-openai.openai.azure.com",
            deployment="text-embedding-3-small", dimensions=1536,
        )],
    ),
)
indexes.create_index(index)
result = indexes.build_index("articles")
print(result.status, result.document_count)
```

## Search examples

```python
from fabric_search import SearchClient, VectorQuery

client = SearchClient(eventhouse, "articles", DefaultAzureCredential(), database="SearchDB")
```

### Keyword search

Use keyword mode when the query depends on exact terms, names, identifiers or lexical relevance.

```python
for hit in client.search("password reset", mode="keyword", top=5):
    print(hit["@search.score"], hit["title"])
```

### Vector search

Use vector search for semantic similarity. The configured vectorizer embeds text, or pass an embedding directly.

```python
for hit in client.search("regain access to my account", mode="vector", top=5):
    print(hit["@search.score"], hit["title"])

# Or pass an embedding created by your application:
client.search(None, vector_queries=[
    VectorQuery(vector=my_embedding, fields="content_vector", k_nearest_neighbors=20)
])
```

### Vector search with a filter

Use a filter to constrain candidates to a category, tenant or date range. Mark those fields `filterable=True` in the
index.

```python
for hit in client.search(
    "returning a purchase",
    mode="vector",
    filter="category eq 'billing'",
    top=5,
):
    print(hit["title"])
```

### Hybrid search

Use hybrid mode when both meaning and exact wording matter. The client combines keyword and vector rankings with
reciprocal rank fusion.

```python
for hit in client.search(
    "invoice for a cancelled order",
    mode="hybrid",
    filter="category eq 'billing'",
    top=5,
):
    print(hit["@search.score"], hit["title"])
```

See [search parameters](15-search-parameters.md) for query controls and more examples, and the
[SDK reference](14-sdk-reference.md) for clients, methods, options and environment variables.

## Index-build sequence

```mermaid
sequenceDiagram
    autonumber
    actor Operator
    participant Client as SearchIndexClient
    participant Registry as Eventhouse registry
    participant Source as Source table / files
    participant Model as Embedding endpoint
    participant Stage as Staging index table
    Operator->>Client: create_index(SearchIndex)
    Client->>Registry: Validate and save definition
    Operator->>Client: build_index(name)
    Client->>Registry: Claim build lease
    Client->>Source: Read source records
    loop Changed text only
        Client->>Model: Embed chunks not in cache
        Model-->>Client: Vectors
    end
    Client->>Stage: Write complete replacement table
    Client->>Registry: Record build result
    Client->>Stage: Guarded swap to live index
    Client-->>Operator: IndexBuildResult
```

## Search sequence

```mermaid
sequenceDiagram
    autonumber
    actor Caller
    participant SDK as SearchClient
    participant Policy as Identity and permission checks
    participant Embed as Vectorizer (when needed)
    participant EH as Eventhouse
    Caller->>SDK: search(text, filters, user identity)
    SDK->>Policy: Validate identity, index fields and policy
    Policy-->>SDK: Authorized query plan
    opt Text vectorization requested
        SDK->>Embed: Embed query text
        Embed-->>SDK: Query vector
    end
    SDK->>EH: One parameterized KQL search
    EH->>EH: Apply permissions, filters, ranking and fusion
    EH-->>SDK: Ranked document window
    SDK-->>Caller: Lazy paged results
```

## How permissions flow

```mermaid
flowchart LR
    APP["Application validates the caller"]
    USER["user_id / user_token / user_assertion"]
    SDK["SDK checks identity before model calls"]
    AGENT["Agent mode: SDK adds user/group/label filter"]
    DELEGATE["Delegated mode: query runs as user"]
    RLS["Eventhouse row-level security"]
    SOURCE["Source documents"]
    VECTOR["Vector index tables"]
    APP --> USER --> SDK
    SDK --> AGENT --> SOURCE
    SDK --> DELEGATE --> RLS --> SOURCE
    RLS -. full_access_ids only .-> VECTOR
    AGENT --> VECTOR
```

Agent-mode identity is checked by the SDK and permissions are applied in each query. In delegated mode, Eventhouse sees
the user's token and row-level security enforces the source policy; users do not get direct access to vector tables.
See [identity and security](06-identity-and-security.md) before enabling user-scoped search.

## Choose an engine

| Backend | Choose it when |
|---|---|
| Eventhouse | You need a shared, persistent index and interactive app or agent search directly in Eventhouse. |
| Spark | The index is in a Lakehouse and searches are notebook or batch work; each search runs Spark work. |
| In-process | Data is small enough to fit in one process, or you need an offline test/demo with `SearchClient.from_documents`. |

For Lakehouse vector indexing without Spark, see [`DeltaLakehouseStore`](10-lakehouse.md#without-spark).
