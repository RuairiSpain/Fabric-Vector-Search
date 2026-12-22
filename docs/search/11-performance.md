# 11. Performance

## What a search costs

The search itself is one request to the Eventhouse: vector search, keyword search, fusion, permission rules, facets and
the documents of the first page. Later pages are look-ups by key. Before the search, the client sends these small
requests, one after the other:

| Request | Sent | Avoid it by |
|---|---|---|
| index definition | on every search | `index_definition=` on the client, which then does not notice changes to the index |
| state of the vector index | on every vector or hybrid search, except in delegated mode | – (read each time, so that a search never uses clusters that were replaced) |
| average document length | on the first keyword search, then once an hour; never on an index with permission fields or labels | – |

A vector or hybrid search is therefore three requests, or two with `index_definition=`. Outside the Eventhouse:

| Step | Typical time | Avoid it by |
|---|---|---|
| embedding the query | tens to low hundreds of ms | reusing the client: it caches embeddings by text |
| group look-up (`user_id=`) | two Microsoft Graph calls, then none for that user for 5 minutes | `group_ids=` |
| token exchange (`user_assertion=`) | first search of a user | – |
| reranking | about 5 ms (`feature`) to over 1 s (chat model); see [Relevance](04-relevance.md) | a cascade, a score cache |
| rewrites, answers, planning | 0.3 to 4 s per model call | only where they improve results |

Embeddings and rerank scores are not cached for searches that depend on a user.

Create one client per index and share it between threads. It keeps connections, tokens, the group ids of each user
(5 minutes) and keyword statistics (1 hour).

## Expected latency

> These numbers come from a **model**, not from measurements on Fabric. `tools/latency_model.py` starts from Microsoft's
> [published benchmark of Azure Data Explorer](https://techcommunity.microsoft.com/blog/azuredataexplorer/optimizing-vector-similarity-search-on-azure-data-explorer-%E2%80%93-performance-update/4033082)
> (409.6 million vectors compared in 7.6 s on 29 nodes). Fabric does not publish node counts, so read the columns as
> relative sizes. The model counts the search request only. Add about 20 to 30 ms, its own figure for a small request,
> for each request that comes before the search.

First page of 10 results, vector query, 1,536 dimensions, 16-bit vectors, balanced effort, no embedding call,
milliseconds as p50 / p95:

| Chunks | Clusters | Read per query | Rows compared | about 8 nodes | about 29 nodes | exact search, 8 nodes |
|---|---|---|---|---|---|---|
| 1 M | 1,024 | 24 | 27 k | 70 / 126 | 62 / 115 | 397 |
| 5 M | 4,096 | 48 | 67 k | 104 / 182 | 72 / 130 | 560 |
| 10 M | 8,192 | 64 | 90 k | 122 / 211 | 77 / 138 | 948 |
| 300 M | 65,536 | 128 | 674 k | 447 / 730 | 173 / 292 | 20,300 |

A page of 100 adds about 15 ms. The next page takes 29 / 61 ms whatever the size.

**Delegated mode is exact search** over the rows the user may read, because users cannot read the vector index tables.
Take the last column as its upper bound, and use agent mode for large indexes.

**300 million chunks** need about 1.8 TB of hot cache for the two copies of the vectors. Shorter embeddings,
[compression](02-indexes-and-ingestion.md#vector-compression) and a short hot period on the vector column of the
document table reduce it. Check recall at this size.

## Measure your own

```bash
python tools/latency_bench.py --endpoint https://<host> --trusted-kusto-host <host> \
  --database VectorsDB --index docs --vector-field content_vector --dims 1536 --pages 10 50 100 --iterations 50
```

`results.get_debug_info()` returns `vectorize_ms`, `retrieve_ms`, `rerank_ms`, `total_ms` and the time Eventhouse
reports for the query.
