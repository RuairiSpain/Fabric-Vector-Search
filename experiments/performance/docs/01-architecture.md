# 01 · Architecture

## Components

```
Fabric Python notebook (1 node, 2-64 vCores)
│
├── fabric_vecindex.VectorIndexManager      unchanged: full / partial index, policy, presets, warm start, validation
│        │ calls the VectorStore interface
│        ▼
├── fvx_perf.FastLakehouseStore             implements VectorStore without Spark
│        │
│        ├── tableio.DeltaRsIO              DuckDB reads (filter / sample / stream Arrow batches)
│        │                                  delta-rs writes, MERGE, DELETE, Change Data Feed, compaction
│        ├── layout.SortedSpill             groups rows by cluster_id range in RAM, spills to local disk past a budget
│        ├── codecs.Codec                   float32 / bfloat16 / float16 / int8 / binary encode, decode, score
│        └── memsearch.MemoryIVF            in-RAM compressed IVF for millisecond queries
│
└── fvx_perf.kernels  ──►  fvx_perf._native (Rust, PyO3, rayon)  or  fvx_perf._reference (NumPy)
                             crates/fvx-py  ──►  crates/fvx-core
```

`fvx_perf.accelerate()` also swaps `assign`, `_cluster_sums` and `l2_normalize` inside `fabric_vecindex`, so
training, nprobe tuning and health checks use the Rust kernels whatever store is used (Spark Lakehouse,
Eventhouse, or this one).

## Full build data flow

1. **Watermark**: source Delta version (CDF mode), max of a change column, or "now".
2. **Sample** (DuckDB `USING SAMPLE reservoir`) → normalise (cosine) → optional truncation → e-means training
   (built-in or FAISS; warm start from the previous centroids when the data still fits them).
3. **Codec calibration** on a sample (int8: per-dimension 0.5–99.5 percentile range; binary: per-dimension mean).
   Stored per version in `<src>_veccodec_v<N>`.
4. **Stream** the source as Arrow record batches (`batch_rows`, default 100 000) at the watermark version
   (time travel), convert `list<float>` to a NumPy matrix **without per-row objects** (flat Arrow value buffer).
5. Per batch, in Rust: normalise → fused assign (sgemm tile + arg-max, the n × nlist matrix never exists) →
   encode codes (+ rescore copy).
6. **Route** rows into `sort_buckets` contiguous cluster_id ranges; spill to local disk past `memory_budget_bytes`.
7. **Write** buckets in order, each sorted by cluster_id, as bounded chunks (256 MB, one Delta commit
   each) into the not-yet-active version. Files therefore hold narrow cluster_id ranges and delta-rs records min/max statistics, so
   `cluster_id IN (...)` reads skip most files. No `OPTIMIZE ZORDER` pass (which re-reads and rewrites everything).
8. List sizes → centroid table; tune nprobe; activate (state table append); keep the previous version.

## Partial index

| change_mode | detects | how |
|---|---|---|
| `cdf` | inserts, updates, deletes | `load_cdf(start, end)`; latest change per id wins (a delete followed by a re-insert keeps the row) |
| `column` | inserts, updates | `change_column > watermark` |
| `antijoin` | inserts, deletes | id sets of source vs index |

Upserts go through delta-rs `MERGE` on `id`; deletes through `DELETE ... WHERE id IN (...)` in chunks of 1 000.
Rows whose vector became invalid (NaN, zero length) are removed from the index.

## Index table layout

| column | type | when |
|---|---|---|
| id | string | always |
| cluster_id | int | always |
| embedding | array<float> | `vector_codec="float32"` (same as the Spark store, readable by Spark / SQL endpoint) |
| code | binary | other codecs (fixed width per row) |
| rescore | binary | `keep_original` ≠ none (bfloat16 / float16 / float32 copy for re-ranking) |
| indexed_at | timestamp (UTC) | always |

Table property `delta.enableDeletionVectors=false` is set on creation, because delta-rs cannot write to tables
that use deletion vectors.

## Search

* **Delta index**: probe nprobe nearest centroids → DuckDB reads only `id, code[, rescore]` for those lists
  (column projection + file skipping) → score codes (Rust) → top `k × oversampling` → re-rank with the rescore
  copy → top k. Rows changed after the watermark are scanned exactly from the source (CDF / change column) and
  deleted ids are removed, so results are always fresh.
* **In memory**: `load_in_memory()` keeps codes sorted by list with CSR offsets; each probed list is a contiguous
  slice and one Rust call scores all of them.

## Why each step is faster than the Spark store

| Step | Spark store | This store | Expected effect |
|---|---|---|---|
| Start-up | Spark session | Python kernel | minutes → seconds on small/medium jobs |
| Read | JVM → Arrow → pandas → per-row NumPy | DuckDB → Arrow → one flat buffer | fewer copies, no per-row objects |
| Assign | NumPy GEMM + full argmin per chunk | fused tile GEMM + arg-max in cache | less memory traffic |
| Write | rows in arrival order, then Z-order rewrite | sorted chunks, no rewrite | removes one full read + write |
| Storage / scan bytes | float32 (4 B/dim) | bf16 2 B, int8 1 B, binary 1/8 B | 2–32× less I/O per probe |

These are design expectations. Measured numbers belong in [07-benchmarking-and-acceptance](07-benchmarking-and-acceptance.md).
