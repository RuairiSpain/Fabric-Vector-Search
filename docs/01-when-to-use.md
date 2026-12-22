# When to use this, and when not to

## The short version

Use the **vector index** when you have **more than about 50,000 embeddings** in an
**Eventhouse or a Lakehouse**, you search them by **cosine similarity**, and brute-force
scoring is too slow or uses too much capacity.

## Decision table

| Your situation | Best choice | Why |
|---|---|---|
| Fewer than ~50,000 vectors, or a WHERE filter already narrows a query to fewer than ~50,000 rows | **Exact search** (Eventhouse `series_cosine_similarity`, SQL `VECTOR_DISTANCE`, or `mgr.search_exact`) | Exact and fast enough. An index adds upkeep for no gain. Microsoft recommends exact search below 50,000 vectors in the SQL engine, and the same logic applies here. |
| Transactional app, frequent row updates, selective relational filters, low latency for many concurrent users | **SQL database in Fabric** with `CREATE VECTOR INDEX` (DiskANN) | The engine maintains the index on INSERT/UPDATE/DELETE, applies WHERE filters during the search, and the optimizer chooses between ANN and exact search. |
| Keyword + vector hybrid search, reranking, chunking and permissions over data that stays in Fabric | **`SearchClient`** ([guides](search/README.md)) | A Python client that searches an index in your Eventhouse. |
| The same as a managed service with a REST API, SLA and support | **Azure AI Search** | This package is a library, not a service. |
| Embeddings already in an **Eventhouse**: streaming or telemetry data, KQL users, more than ~1M vectors, query cost or latency matters | **Vector index in the Eventhouse** | No ANN index exists there by default. Probing a few clusters cuts the rows scored per query by roughly `nlist / nprobe`. |
| Embeddings in a **Lakehouse**: batch similarity joins, deduplication, recommendations, RAG over a curated Delta table | **Vector index in the Lakehouse** | No vector index exists in Delta. Z-ordered cluster files let Spark skip most of the table, and in-memory mode gives millisecond searches inside a notebook. |
| Hundreds of millions of vectors that must be served at millisecond latency to an external app | A dedicated vector service (Azure AI Search, Cosmos DB / PostgreSQL with DiskANN, and similar) | Notebook and KQL query start-up overhead dominates at that latency target. |

## What makes this different from a plain IVF index

* **e-means training.** The authors report that e-means matches Lloyd k-means quality in about
  a tenth of the passes. In our synthetic tests the built-in e-means trained about 4x faster than
  NumPy Lloyd k-means, with similar or lower error. **Cheap rebuilds** make automatic re-indexing practical.
* **Freshness without rebuilds.** Rows that arrive after the last index pass are searched
  exactly (the "tail"). The partial index then moves them into clusters. Search never misses new data.
* **Self-monitoring.** It measures drift, growth, recall and balance on a schedule, and
  re-indexes against admin thresholds.
* **Drop-in.** Your table and pipelines stay as they are. Everything lives in sidecar objects.

## When **not** to use it

* You need **exact** results every time (compliance, deduplication with a legal standard). Use exact search.
* Queries are dominated by **highly selective filters** (one tenant out of thousands). Filter
  first, then search exactly, or use SQL database DiskANN, which filters during the search.
* **Maximum inner product** search on un-normalised vectors (some recommender models). IVF with
  Euclidean clustering is weaker there; v1 supports `cosine` and `euclidean` only.
* Fewer than ~50,000 rows. See the first row of the decision table.

## Cosine similarity and normalisation

Semantic search compares the **direction** of two embeddings, so the length of a vector should
not matter. With `metric="cosine"` (the default) the accelerator:

1. L2-normalises every stored vector and every query to length 1. For unit vectors,
   `dot(a, b) = cos(a, b)`, and the Euclidean ranking equals the cosine ranking.
2. Trains **spherical** e-means (`spherical=True` in FAISS), so the centroids stay on the unit
   sphere and a query is routed to the clusters it is most *similar* to, not merely *closest* to.
3. Drops zero-length and NaN/inf vectors, which have no defined cosine, and logs them.

In the Eventhouse, KQL scoring uses `series_cosine_similarity`, which is scale-invariant, so
results are correct even for rows the ingest-time update policy stored un-normalised.

`05_validation` proves this on your data. Its checks confirm that all stored norms are 1 (within
bfloat16 tolerance in the Eventhouse) and that the dot-product top-10 on normalised vectors
equals the cosine top-10 on the raw vectors.
