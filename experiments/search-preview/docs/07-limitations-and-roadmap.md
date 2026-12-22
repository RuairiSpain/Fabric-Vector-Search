# 7. Limitations and road to GA

## Known limitations (0.1.0a1)

- **Not yet run on live Fabric.** The Spark and KQL backends have not been executed against live
  services. The planner, fusion, thresholds, paging, rerank and filter compilers are tested through the
  in-memory backend, and the KQL text is checked for its structure.
- **Latency.** Lakehouse queries are Spark jobs, which take seconds. For interactive use, choose
  Eventhouse or `MemoryBackend.from_store`.
- **Filter counts.** preFilter counts the filtered rows, which is one extra query, cached for
  `count_cache_seconds`. On a huge Lakehouse table with unselective, non-skippable filters this count is
  a scan.
- **Paging.** `skip` pages over the fused candidate pool (`k_nearest` / `keyword_k`). Deep paging needs
  larger pools, as in AI Search.
- **BM25.** There is no stemming, no language analyzers and no phrase or proximity queries. Eventhouse
  df counts use Kusto `has` tokenisation.
- **Keyword freshness (Lakehouse).** Rows appear in the keyword index after `refresh()`. Vector
  freshness is unchanged: the root package's tail covers new rows.
- **Null handling.** Membership on a null value is false before negation. Eventhouse string
  columns may represent missing strings as empty strings, not nulls.
- **One filter per request** in the tier 1 `preview.SearchClient`. The client SDK (`preview.documents`) supports
  per-vector-query filters (`filter_override`), see docs/13.
- **The LLM reranker** depends on the model following the JSON format. Missing scores count as 0.

## Road to GA

1. Run notebook 05 on real Lakehouse and Eventhouse workloads at 1M, 10M and 100M rows, and record the
   results in this folder.
2. Add CI integration tests against Spark local mode (pyspark plus delta-spark) and the Kusto emulator.
3. Freeze the API, then move it from `fabric_vecsearch.preview` into `fabric_vecindex.search`, with
   deprecation shims under the preview name for one minor release.
4. Tiers 2-4 are implemented in the client SDK (0.3.0a1, docs/12-15). Before GA, validate them live:
   - run the generated KQL on Eventhouse: facet batches, `mv-apply` lambdas, `bitset_count_ones`
     binary scoring, and the RLS policy;
   - run the indexer pipeline against real OneLake folders and Delta tables;
   - run knowledge bases with a real Azure OpenAI deployment and Microsoft Graph tenant.
5. Move the hot kernels (BM25 tokenisation at upload, quantization, Hamming scoring) to the Rust
   experiment when profiles show the Python path is the bottleneck.
