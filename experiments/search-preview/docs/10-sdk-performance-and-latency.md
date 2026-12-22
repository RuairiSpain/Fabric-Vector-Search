# 10. Performance design and expected latency

## Why calls are fast

| Choice | Effect |
|---|---|
| One KQL round trip per search | Vector, keyword, fusion, delete check, ranking and first-page documents all run server-side in one query |
| Keep-alive HTTPS pool and gzip | Avoids a new TCP+TLS handshake on every call (20 to 60 ms each), and makes payloads smaller |
| Vector sent as a query parameter (`declare query_parameters`) | Makes injection impossible and lets Eventhouse reuse the query plan. Floats are sent with 7 significant digits, about 40% fewer bytes. |
| Vectors excluded from `select` by default | 100 hits × 1536 floats would be about 1.5 MB of JSON |
| Ranked window kept on the client, and in continuation tokens | Pages 2 and later are one small id lookup, not a new search |
| Embedding LRU cache | A repeated query text costs no extra Azure OpenAI call |
| Token cache with early refresh | No Entra ID call on the hot path |
| Cached index definition (5 min), IVF state (30 s) and BM25 statistics (1 h) | No metadata round trips per search |
| Client-side L2 normalisation on upload | Keeps the stored vectors unit length to match the centroids, and saves server CPU |
| No cross-request ranked result cache | The SDK no longer requests an Eventhouse query result cache, and `SearchApp` recomputes each request. The older cache-size options do not enable these caches. |
| Stale-version retry | A re-index swap during a query refreshes the state once and retries, with no error |

## Expected latency (ESTIMATES)

> These are **modelled**, not measured on Fabric. The model (`tools/latency_model.py`) is calibrated
> on Microsoft's published Azure Data Explorer benchmark. That benchmark brute-force searched 409.6M
> 1536-d Vector16 embeddings in 7.6 s on a 29-node cluster, and search time was inversely proportional
> to node count. Measure your own workload with `tools/latency_bench.py` and replace the constants.

Assumptions:
- 1536-d embeddings stored with Vector16 and the balanced search effort.
- Client in the same region as the Eventhouse on a warm connection, a vector query (no embedding call),
  no semantic rerank, and about 2 KB of text per chunk.
- 10k fresh, unindexed rows in the tail.

The node counts are compute equivalents: Fabric does not publish node counts per Eventhouse size.

**First page (one search round trip), p50 / p95 in ms:**

| Chunks | nlist | nprobe | Rows scored | ~8 nodes, page 10 | ~8 nodes, page 50 | ~8 nodes, page 100 | ~29 nodes, page 10 | ~29 nodes, page 50 | ~29 nodes, page 100 |
|---|---|---|---|---|---|---|---|---|---|
| 1M | 1,024 | 24 | 27k | 70 / 126 | 76 / 137 | 84 / 149 | 62 / 115 | 69 / 125 | 77 / 138 |
| 5M | 4,096 | 48 | 67k | 104 / 182 | 111 / 192 | 119 / 205 | 72 / 130 | 78 / 140 | 86 / 153 |
| 10M | 8,192 | 64 | 90k | 122 / 211 | 129 / 221 | 137 / 234 | 77 / 138 | 83 / 148 | 91 / 161 |
| 300M | 65,536 | 128 | 674k | 447 / 730 | 453 / 740 | 461 / 753 | 173 / 292 | 179 / 302 | 187 / 315 |

**Next page (id lookup only), p50 / p95:** page of 10: 29 / 61 ms, page of 50: 35 / 71 ms, page of 100: 43 / 84 ms.
This cost does not depend on the corpus size.

**Same corpus without the IVF index (brute force), p50:**

| Chunks | ~8 nodes | ~29 nodes |
|---|---|---|
| 1M | 397 ms | 136 ms |
| 5M | 560 ms | 181 ms |
| 10M | 948 ms | 288 ms |
| 300M | 20.3 s | 5.6 s |

**Search effort, page 10, p50, ~8 nodes:** fast / accurate = 60 / 104 ms at 1M, 84 / 199 ms at 10M, and
237 / 542 ms at 300M.

### What to add on top

| Stage | Typical added latency | How to cut it |
|---|---|---|
| Query embedding (`VectorizableTextQuery`) | Tens to low hundreds of ms per Azure OpenAI call | Cache hits cost 0. Put the Azure OpenAI resource in the same region. |
| Hybrid BM25 | Small at 1M to 10M with selective terms; can add hundreds of ms at 300M when terms are common | `HybridSearch(max_text_recall_size=...)`, `search_fields=` and filters |
| Semantic rerank with an LLM | Several hundred ms to over a second for 50 passages | Use a dedicated in-process reranker (doc 16): a cascade of the feature model and an int8 cross-encoder, estimated at ~15–45 ms, or `parallel_requests=5` on the LLM |
| Semantic rerank, dedicated (0.3.1a1) | Feature model ~5 ms (measured); cascade ~15–45 ms (estimate); cache hit ~0.3 ms | `cache_size=`, smaller stage windows, `max_length=128` with `passage_words` |
| OBO first call per user | One token exchange | Cached afterwards |
| Large pages | About 0.15 ms per document server-side, plus transfer | Select only the fields you show |

### Reading the table

- **Page size barely matters**: 10 → 100 adds about 15 ms. The cost is in scoring vectors, not returning them.
- **1M to 10M** stays roughly 60 to 140 ms p50, because IVF scores 0.8 to 3% of the rows.
- **300M** is feasible but is a sizing exercise:
  - **Hot cache.** 300M × 1536 × 2 bytes ≈ 0.92 TB per copy, and the source table plus the IVF table
    is about 1.8 TB. You need a large Eventhouse.
  - **Ways to cut the cache.** Set a short hot-cache policy on the source table's vector column (the IVF
    table serves queries). Use 512 to 1024-dimension embeddings (`dimensions=` on text-embedding-3).
  - **Recall at nprobe 128 (the balanced cap) over 65,536 lists** may fall short of 0.95. Validate it
    with notebook 05, and use the accurate effort or raise `nprobe_max` if needed.
  - **Partitioning.** Preview queries do not assume a string `cluster_key` from a store setting
    or from column existence alone. Any future preview optimization needs trusted metadata
    for the active generation that also verifies the key population invariant. Apply the key
    filter only to candidate discovery; resolve latest eligible revisions across all clusters for
    those IDs before the final probe test (including moves out of a probed cluster).
  - **Rust experiment kernels.** The int8 and binary quantisation from `experiments/performance` are
    the next step at this scale (tier 2 in the SDK).

## Measure it

```bash
python tools/latency_bench.py --endpoint https://<id>.<region>.kusto.fabric.microsoft.com \
  --trusted-kusto-host <approved-id>.<region>.kusto.fabric.microsoft.com \
  --database VectorsDB --index docs --vector-field contentVector --dims 1536 --pages 10 50 100 --iterations 50
python tools/latency_model.py --nodes 4 8 29 --dims 1536      # the model behind the tables
```

`get_debug_info()` on any result returns `vectorize_ms`, `retrieve_ms`, `rerank_ms`, `total_ms`, the
Kusto time and, with `debug=True`, the KQL that ran.

Before claiming a partition benefit, compare aligned cold/warm workloads for the same data,
active version state, probe counts, filters and tail size. Record the live query plan, partition
policy and extent partitioning status, scanned versus total extents and bytes, cache hit rate,
server CPU and p50/p95 latency, plus candidate/result equality and recall with cluster moves.
The source checkout does not establish pruning or a latency improvement.
