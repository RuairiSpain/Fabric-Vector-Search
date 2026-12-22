# 1. Getting started

## Install

There is no published release yet. Build the wheel in a clone of this repository:

```bash
python -m pip wheel --no-deps -w dist .
```

| Install | For |
|---|---|
| `fabric_search-*.whl` | the clients; Python standard library only |
| `[identity]` | managed identity, service principal, on-behalf-of (`azure-identity`) |
| `[indexing]` | training vector indexes (NumPy, pandas, azure-kusto-data); Fabric notebooks have the first two |
| `[lakehouse]` | Lakehouse indexes without Spark |
| `[rerank]` | the ONNX cross-encoder reranker |
| `[crypto]` | client-side encryption |
| `[pdf]` | text from PDF files |

In a Fabric Spark notebook, add the wheel to an **Environment** and attach it to the notebook. A Python notebook installs
it with `%pip install` instead.

## Try it without Fabric

```python
from fabric_search import SearchClient
from fabric_search.indexes import SearchIndex, SearchableField, SimpleField

index = SearchIndex(name="articles", fields=[
    SimpleField(name="id", type="Edm.String", key=True),
    SearchableField(name="title"),
    SimpleField(name="category", type="Edm.String", filterable=True, facetable=True)])

client = SearchClient.from_documents(index, [
    {"id": "1", "title": "Reset your password", "category": "account"},
    {"id": "2", "title": "Download an invoice", "category": "billing"}])

for doc in client.search("password", filter="category eq 'account'"):
    print(doc["@search.score"], doc["title"])
```

`from_documents` keeps the index in memory and runs the same query planner, filters and scoring. Use it in tests.

## Search a Fabric Eventhouse

**1. Approve the host.** The clients refuse to send a token to an Eventhouse that your code has not named. Run
this once at start-up, before you create a client. There is no environment variable for it, so a configuration
file cannot redirect your tokens.

```python
from fabric_search.identity import trust_kusto_hosts

trust_kusto_hosts("trd-abc123.z4.kusto.fabric.microsoft.com")
```

**2. Create an index over a table you already have**, and build it. This runs in a Fabric notebook, or anywhere
with access to the table, the Eventhouse and the embedding model.

```python
from azure.identity import DefaultAzureCredential
from fabric_search.indexes import SearchIndexClient

eventhouse = "https://trd-abc123.z4.kusto.fabric.microsoft.com"
indexes = SearchIndexClient(eventhouse, DefaultAzureCredential(), database="VectorsDB")

index = indexes.create_index_from_table(
    "support_articles", key="article_id", text="body", title="title", filters=["category", "updated_at"],
    options={"source": {"workspace": "Support", "lakehouse": "SupportLake"},
             "embedding": {"endpoint": "https://my-aoai.openai.azure.com"}})

result = indexes.build_index(index.name)        # "support_articles_search"
print(result.status, result.document_count, result.errors)
```

`create_index` takes a full `SearchIndex` when you want to choose every field; see
[Indexes and ingestion](02-indexes-and-ingestion.md).

**3. Search.** The index remembers how to embed the query, so the call only needs text.

```python
from fabric_search import SearchClient

client = SearchClient(eventhouse, "support_articles_search", DefaultAzureCredential(), database="VectorsDB")

for doc in client.search("I can't sign in", filter="category eq 'account'", top=5):
    print(doc["@search.score"], doc["title"])
```

`fabric_search.aio` has the same clients with async methods.

**4. Keep it up to date.** Run `build_index` on a schedule. It embeds only text that changed and replaces the
index in one step. See [builds](02-indexes-and-ingestion.md#build).

## Permissions

| Who | Needs |
|---|---|
| The app or agent that searches | *Viewer* on the KQL database (share the item, or `.add database <name> viewers`; no workspace role), *Cognitive Services OpenAI User* when the index embeds the query |
| The job that builds | *Admin* on the KQL database (it creates and renames tables), read access to the source, *Cognitive Services OpenAI User* |
| Users, when queries run as them | *Viewer* on the KQL database |
