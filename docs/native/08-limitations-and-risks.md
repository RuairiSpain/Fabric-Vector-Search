# 08 · Limitations and risks

## Not verified yet

* **Rust code not compiled in the authoring environment.** It was written against the NumPy reference and is
  compiled, linted and parity-tested by CI. Expect the first CI run to surface fixes (most likely lint or API-version nits).
* **No run on Fabric yet.** OneLake auth through `notebookutils`, delta-rs / DuckDB versions in the runtime,
  `%%configure` sizes and real speed-ups must be confirmed with notebooks 00 and 05.
* **DeltaRsIO tested by CI only** (local Delta folder), not in the authoring environment.

## Deletion vectors

delta-rs cannot write to tables that use deletion vectors. Consequences:
* Index tables are created by this store with `delta.enableDeletionVectors=false` — do not turn it on, and do not let
  Spark maintenance jobs enable it on `_vecindex_` tables.
* The **source** table is only read. Whether your runtime's delta-rs reads a deletion-vector table correctly must be
  confirmed (preflight flags it; notebook 05 part B checks coverage and recall). If not: `REORG TABLE <source>
  APPLY (PURGE)` before builds, disable deletion vectors on the source, or keep that table on the Spark store.

## Other limits

| Area | Limit | Mitigation |
|---|---|---|
| Scale | one node; build streams data, but sampling, codes for one bucket and the tail must fit memory | spill is automatic; above ~50 M rows use the Spark store (or a future `mapInArrow` path) |
| CDF | Change Data Feed rows for deletes must carry the vector column to be filtered; null vectors are dropped | standard Delta CDF does |
| Antijoin mode | reads all ids of source and index each run | prefer `cdf` or `column` for large tables |
| Euclidean | only float codecs | int8 / binary are cosine-only by design |
| Index readers | `code` / `rescore` columns are opaque bytes | use `vector_codec="float32"` if Spark / SQL must read vectors |
| Concurrency | two writers on the same index version | schedule 02 and 04 so they do not overlap (pipeline dependency) |
| Tokens | static token per table open | options are re-fetched on every open; very long single writes (> token lifetime) could fail — lower `batch_rows` × buckets or split the build |
| CPU targets | baseline x86-64 build | runtime-dispatched AVX2 / AVX-512 / VNNI kernels (`multiversion`) are a follow-up |

## Follow-ups (from the plan, not in this drop)

1. Pure-Rust I/O (`delta-rs` + `object_store` crates directly, no Python in the loop) — only if benchmarks show
   Python-side Arrow handling is a bottleneck.
2. Memory-mappable IVF file in `Files/` for instant `load_in_memory`.
3. Spark `mapInArrow` path using the same kernels for > 50 M rows.
4. Runtime CPU dispatch; asymmetric binary scoring (float query × bit codes).
5. Fused e-means pass in Rust (assignment + sums in one sweep) to cut training time further.
