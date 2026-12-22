# 2. Getting started on Fabric

Examples that embed query text or rerank results need `FABRIC_VECSEARCH_ENABLE_PREVIEW=1` set
by the operator before constructing the client. For the default profile, supply existing
vectors and leave reranking off. See the [runtime matrix](12-sdk-feature-matrix.md).

## 2.1 Install

Put both wheels in a **Fabric Environment** and attach it to the notebook (installs on the driver and the
Spark executors):

- `fabric_vecindex-0.2.0-py3-none-any.whl` (root package)
- `fabric_vecsearch_preview-0.1.0a1-py3-none-any.whl` (this preview)
- `azure-kusto-data` (Eventhouse only)

For a quick trial you can use `%pip install` from `Files/wheels/` instead. Note that `%pip install`
installs on the driver only, so the Lakehouse keyword index *build* still needs the Environment.

## 2.2 The search profile (admin)

The profile is a JSON file that the admin owns. It decides how the index may be queried:

```python
from fabric_vecsearch.preview import SearchProfile, FilterTuning, VectorizerSpec
profile = SearchProfile(
    name="docs",
    text_fields=["title", "content"],                 # searchable (BM25)
    content_field="content",                          # what the reranker reads
    filterable_fields={"category": "string", "year": "int", "published_at": "datetime"},
    retrievable_fields=["title", "category", "year", "url"],   # None = any column
    vectorizer=VectorizerSpec(kind="azure_openai", model="text-embedding-3-large", dimensions=1024),
    filters=FilterTuning(exact_max_rows=20_000, min_selectivity=0.01, max_nprobe_boost=8.0),
    max_top=1000, max_skip=10_000, rerank_window=50, rrf_k=60)
profile.save("/lakehouse/default/Files/vecsearch/docs.profile.json")
```

- **Filtering:** only columns in `filterable_fields` may appear in a filter.
- **Select:** only columns in `retrievable_fields` may be selected.
- **Vectorizer check:** the `vectorizer` spec is compared with the query vectorizer every time a
  client is created. Lakehouse vector requests use the current generation’s width, including
  after a rebuild. Eventhouse generation metadata does not establish the width of current source rows.

## 2.3 Pick a backend

| Backend | Use when | Query latency (typical) |
|---|---|---|
| `LakehouseSearchBackend(spark, LakehouseStore(...), text_fields)` | Lakehouse index, any size | seconds (Spark jobs) |
| `EventhouseSearchBackend(EventhouseStore(...), text_fields)` | Eventhouse index; interactive apps | tens to hundreds of ms |
| `MemoryBackend.from_store(store, source_pdf, text_fields=...)` | Up to a few million rows that fit in notebook memory; reuses the active centroids | ms |
| `MemoryBackend.from_pandas(df, ...)` | Tests and prototypes | ms |

## 2.4 First queries

```python
from fabric_vecsearch.preview import SearchClient, VectorQuery, SearchRequest, field
client = SearchClient(backend, profile, vectorizer=vectorizer, reranker=None)

client.search(vector_queries=[VectorQuery(text="refund policy")], top=5)                        # vector
client.search(search="SKU-4471", top=5)                                                          # keyword
client.search(search="refund SKU-4471", vector_queries=[VectorQuery(text="refund SKU-4471")])    # hybrid
client.search(vector_queries=[VectorQuery(text="refund policy", min_score=0.4)],
              filter=(field("region") == "emea") & (field("year") >= 2025),
              top=10, skip=10, select=["title", "url"], include_total_count=True, debug=True)
```

The Eventhouse notebook client checks active-state integrity at construction. On the
default vector route, an active generation must match the query dimension and metric
before any planning query: this includes small or selective `preFilter` sets that the
planner scans exactly, and an empty watermark that would otherwise fall back to exact
scoring. The indexed query rechecks the state it reads. With no active generation, or a
compatible generation with an empty watermark, this route scores the current source
exactly and keeps the filter mode: `preFilter` filters before the top-k cut; `postFilter`
takes the exact top k × `post_filter_overfetch` and `strictPostFilter` the exact top k,
then filters those candidates. Keyword-only and explicit
`VectorQuery(..., exhaustive=True)` requests do not depend on generation compatibility.

`SearchResults.results` is a pandas DataFrame with these columns:

| Column | Meaning |
|---|---|
| `id` | Row id |
| `rank` | 1-based rank |
| `score` | Similarity, BM25 or RRF |
| `<list>_score`, `<list>_rank` | Score and rank in each input list (`vector0`, `text`, or your `VectorQuery.name`) |
| `reranker_score` | When `rerank=True` |
| Selected columns | Whatever you passed in `select` |

`SearchResults.total_count` and `.debug` are filled when you ask for them.
