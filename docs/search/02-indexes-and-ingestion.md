# 2. Indexes and ingestion

An index is a definition stored in the KQL database plus one table with its documents. `SearchIndexClient`
creates the definition, `build_index` fills the table, and `SearchClient` reads it.

## Define an index

```python
from fabric_search.indexes import (
    AzureOpenAIEmbeddingSkill, AzureOpenAIVectorizer, DataSource, FieldMapping, SearchDefaults, SearchIndex,
    SearchableField, SemanticConfiguration, SimpleField, SplitSkill, VectorField, VectorSearchProfile)

aoai = "https://my-aoai.openai.azure.com"
index = SearchIndex(
    name="docs",
    fields=[
        SimpleField(name="id", type="Edm.String", key=True),
        SimpleField(name="parent_id", type="Edm.String", filterable=True),
        SearchableField(name="title"),
        SearchableField(name="content", analyzer_name="en.lucene"),
        SimpleField(name="category", type="Edm.String", filterable=True, facetable=True),
        VectorField(name="content_vector", dimensions=1536)],
    vector_profiles=[VectorSearchProfile(vectorizer=AzureOpenAIVectorizer(
        endpoint=aoai, deployment="text-embedding-3-small", dimensions=1536))],
    semantic_configurations=[SemanticConfiguration(title_field="title", content_fields=["content"])],
    search_defaults=SearchDefaults(mode="hybrid", top=10, group_by="parent_id"),
    data_source=DataSource(
        kind="lakehouseTable", workspace="Support", lakehouse="SupportLake", table="articles",
        field_mappings=[FieldMapping(source="article_id", target="id"), FieldMapping(source="body", target="content")],
        skills=[SplitSkill(source="content", max_length=2000, overlap=200),
                AzureOpenAIEmbeddingSkill(source="content", target="content_vector", endpoint=aoai,
                                          deployment="text-embedding-3-small", dimensions=1536)],
        parent_key_field="parent_id"))
```

| Object | Purpose |
|---|---|
| `SimpleField`, `SearchableField`, `VectorField`, `ComplexField` | the fields; `ComplexField(collection=True)` holds a list of objects |
| `VectorSearchProfile` | metric, search and build effort, vectorizer, compression |
| `SemanticConfiguration` | what the reranker, captions and answers read |
| `ScoringProfile`, `SynonymMap`, `CustomAnalyzer`, `SearchSuggester` | relevance and typing aids; see [Queries](03-queries.md) and [Relevance](04-relevance.md) |
| `DataSource` | where the documents come from and how to prepare them |
| `SearchDefaults` | what `search()` does when the call does not say |

**An existing Eventhouse table.** `SearchIndex(..., source_table="Articles")` searches a table you already load.
Its columns must carry the field names. The SDK never adds columns to a table it did not create, and
`build_index` does not replace one.

**Changing an index.** `create_or_update_index` accepts new fields and settings that existing documents still fit.
A change that makes the stored documents wrong (another embedding model, field type, metric or analyzer) is
refused until you pass `allow_index_downtime=True` and then run `build_index`.

## Data sources

| `kind` | Reads | Needs |
|---|---|---|
| `lakehouseTable` | a Delta table through OneLake | `workspace`, `lakehouse`, `table`; Spark or the `[lakehouse]` extra |
| `eventhouseTable` | a KQL table | `table`; `endpoint` and `database` when it is another database; optional `where` |
| `oneLakeFiles` | files of a Lakehouse | `workspace`, `lakehouse`, `path` |
| `adlsGen2`, `azureBlob` | files of a storage account | `endpoint`, `path` |
| `inline` | dictionaries passed to `build_index(records=...)` | – |

Files become one record each, with the text in `content` (plain text, Markdown, HTML, Word, PowerPoint, and PDF with
the `[pdf]` extra) and the columns `metadata_storage_name`, `_path`, `_size` and `_last_modified`. Set `parsing_mode` to
`json`, `jsonArray`, `jsonLines` or `delimitedText` to read records from the files instead.

`delete_column` leaves soft-deleted rows out. `max_failed_items` sets how many rows may fail before the build
stops; the default is none.

## Skills

Skills run in order on each record before it is written.

| Skill | Does |
|---|---|
| `SplitSkill` | splits text into chunks; each chunk becomes one document, with the key of its row in `parent_key_field` |
| `AzureOpenAIEmbeddingSkill` | embeds a text column |
| `WebApiSkill` | calls your HTTPS endpoint, with the request format of an Azure AI Search custom skill |
| `@skill` | runs your own Python function |

A custom skill is a function that takes a record and returns the columns it adds:

```python
from fabric_search.indexes import skill


@skill(outputs=["category"])
def classify(record):
    return {"category": "billing" if "invoice" in record["content"].lower() else "other"}


source = DataSource(kind="oneLakeFiles", workspace="Support", lakehouse="SupportLake", path="articles",
                    skills=[classify, SplitSkill(source="content")])
```

The index stores the name of the function, not its code. Whoever builds the index passes it:
`indexes.build_index("docs", skills=[classify])`. The build stops before it reads anything when one is missing.

A `WebApiSkill` receives your documents, so its origin has to be approved in code:
`SearchIndexClient(..., allowed_skill_destinations={"https://skills.contoso.com": "api://skills"})`. The value is
the token audience, or `None` to send no token.

There are no built-in skills for OCR, translation or entity extraction. Call the service you prefer from a
`@skill` function.

## Build

```python
result = indexes.build_index("docs")
print(result.status, result.document_count, result.failed_count, result.errors)
```

A build reads the whole source, runs the skills, writes a new table and then swaps it with the live table in one
Eventhouse transaction (`.rename tables`). Searches see the old documents until the swap and the new ones after it.
A build that fails changes nothing. Deleted rows disappear because the new table does not contain them.

- **Cost.** Embeddings are kept in the table `<index>_embcache`, keyed by the model settings and the exact text, so
  a rebuild sends only new or changed text to the model. The rest of the source is read and written again.
- **Empty source.** A source without rows fails the build. Pass `allow_empty=True` if that is what you expect.
- **One at a time.** A build claims the index in the registry. A second build of the same index stops with an error.
- **Permissions.** The swap needs *Admin* on the KQL database.
- **Old table.** The replaced table is dropped after the swap.

**From an app.** Put `build_index` in a notebook and start it as a Fabric job:

```python
poller = indexes.begin_build_index("docs", workspace_id="<workspace id>", item_id="<notebook id>")
print(poller.status())
result = poller.result(timeout=3600)
```

**Adding documents between builds.** `SearchClient.upload_documents(docs, new_keys_only=True)` appends documents
whose keys do not exist yet, and `delete_documents` hides documents by key. An Eventhouse cannot replace one
document atomically, so replacing and merging are refused; the next build applies those changes. Documents added
this way are lost at the next build unless the source has them too.

## The vector index

Without a trained index, vector queries compare every row. That is exact and is fast enough for small tables.
Train an approximate index when queries become slow:

- In a notebook with Spark, `build_index` trains one after each build (`train="auto"`), from 50,000 documents. Below
  that, searches stay exact: the build still succeeds, but `result.vector_index` reports `failed` with the row count and
  Python prints a warning. Pass `train="never"` for small indexes to avoid both.
- `indexes.get_vector_index_manager("docs").maintain()` adds new rows and retrains when the
  [thresholds](../05-reindex-policy-and-thresholds.md) say so. Schedule it when you append documents.

`get_index_status("docs")` shows the last build, whether one is running, and the state of the vector index.

## Vector compression

| `VectorCompression` | Stored per 1536-d vector | Use |
|---|---|---|
| none | about 3 KB (16-bit floats) | the default |
| `kind="scalar"` | plus about 1.5 KB | half the scan, almost exact |
| `kind="binary"` | plus 192 bytes | 1/16 of the scan; needs rescoring; cosine only |
| `kind="binary", truncate_dimensions=512` | plus 64 bytes | models with shortened embeddings, such as text-embedding-3 |
| `discard_originals=True` | codes only | least storage; no rescoring and no exact search |

The codes find `k × oversampling` candidates, and the original vectors rescore them.

## Analyzers and synonyms

Built-in analyzers: `standard.lucene` (default), `standardasciifolding.lucene`, `keyword`, `simple`, `stop`,
`whitespace`, `pattern`, `en.lucene` / `en.microsoft` (Porter stemming) and `es.*`, `fr.*`, `de.*`, `pt.*`, `it.*`,
`nl.*` (stop words and light stemming). Define your own from components:

```python
from fabric_search.indexes import AnalysisComponent, CustomAnalyzer, SynonymMap

sku = CustomAnalyzer(name="sku", tokenizer="keyword",
                     token_filters=["lowercase", AnalysisComponent("edgeNGram_v2", min_gram=2, max_gram=12)])
print(indexes.analyze_text("docs", "Running shoes", field_name="content"))

indexes.create_synonym_map(SynonymMap(name="travel", synonyms=["usa, united states, america", "colour => color"]))
```

Text is analyzed by the SDK. A field with a non-default analyzer gets a hidden column `fvs_t_<field>` with its
terms, so documents written by other tools must go through `build_index` to be found. Synonyms are expanded when
a query runs (`SearchableField(synonym_map_names=["travel"])`), so changing a map needs no rebuild.

## Deleting

`delete_index` removes the definition only. The document table, the vector index tables `<index>_VecIndex_v<n>`,
`<index>_VecCentroids_v<n>`, `<index>_VecState`, `<index>_VecLog` and `<index>_VecLock`, the functions
`<index>_VecSearch`, `<index>_VecSearchRows` and `<index>_VecSearchExact`, and `<index>_embcache` stay until you drop
them in the KQL database.
