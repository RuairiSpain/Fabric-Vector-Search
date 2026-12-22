# Plan: Rust native engine for the Lakehouse indexer

Status: **first drop implemented** in [`experiments/performance`](../experiments/performance/README.md) (revised
Phase 1 below: Rust kernels + delta-rs/DuckDB from Python, sorted write, codecs, truncation). The Rust code is
compiled and parity-tested by CI, not yet run on Fabric. It extends `fabric_vecindex` 0.1.x; nothing here changes
the Eventhouse path.

## 1. Summary

The Python package works, but a Lakehouse build spends most of its time and capacity moving data,
not doing maths. Spark reads the Delta table, converts rows to pandas, NumPy does the distance
maths, and Spark writes the index table and then rewrites it again with Z-order.

The native engine replaces that path with one Rust library, called from Python, that:

1. streams the source Delta table straight from OneLake as Arrow batches (no Spark, no JVM, no pandas);
2. normalises, optionally truncates and compresses each vector in the same pass;
3. assigns each vector to its cluster with a fused, multithreaded, SIMD kernel;
4. writes the index table already sorted by `cluster_id`, so no OPTIMIZE / Z-order pass is needed;
5. writes a compact, memory-mappable IVF file for fast in-memory search, with optional
   compressed vectors (bfloat16, int8, binary) and Matryoshka truncation, like Azure AI Search.

It runs in a Fabric **Python notebook** (single node, 2 to 64 vCores) for tables up to tens of
millions of rows, and inside Spark tasks (`mapInArrow`) for larger tables.

**Goals.** Lower capacity units (CU) per build, shorter builds, smaller indexes, faster in-memory
search, same recall targets as today.

**Non-goals.** Changing the Eventhouse path (search runs inside the Kusto engine, where custom code
cannot run). Replacing FAISS for research use. GPUs (not available as a Fabric node type today).

## 2. Where the time goes today

| Step (Lakehouse, Python package) | What happens | Main cost |
|---|---|---|
| Sample for training | Spark read, `toPandas`, NumPy array | JVM to Python conversion |
| Train centroids | e-means on 256 x nlist rows | Maths (now 3.2x faster after the scatter-add fix) |
| Assign every row | Spark UDF per partition, NumPy per batch | Conversion, then maths |
| Write index table | Spark Delta write of id, cluster_id, vector | Full rewrite of every vector |
| Z-order by cluster_id | OPTIMIZE ZORDER | A second full rewrite |
| Search (in memory) | Load index table into NumPy / FAISS | Full float32 copy in memory |

Measured in the sandbox (100k x 384, 512 lists): training 29.4 s, then 9.3 s after the fix, and
assignment of all rows 0.7 s. At 10M rows the training sample is about 10% of the table and the
full read, assign and two rewrites dominate. That is where the native engine aims.

## 3. Architecture

```
OneLake (abfss://...onelake.dfs.fabric.microsoft.com)
   |  delta-rs (deltalake crate) + object_store (Azure, Fabric endpoint, bearer token from notebookutils)
   v
Arrow RecordBatch stream  (FixedSizeList<f32> or List<f32> column, zero-copy slices)
   |  per batch, on a rayon thread pool:
   |    L2-normalise (cosine)  ->  truncate to D' dims (MRL) -> re-normalise
   |    assign: fused GEMM + arg-max against centroids (bf16 / f32), never materialising N x nlist
   |    encode: f32 | f16 | bf16 | int8 (calibrated) | binary (sign bits)
   v
Bucket by cluster_id (in-memory spill to local disk if needed)
   |
   +--> Delta index table  (sorted by cluster_id; row groups aligned to lists -> file skipping without OPTIMIZE)
   +--> IVF file in Files/ (centroids, list offsets, ids, packed codes; memory-mappable)
   +--> state + log rows (same tables and JSON as today)
```

### Components

| Crate / module | Job |
|---|---|
| `fvx-core` (Rust library) | Kernels: normalise, truncate, encode/decode, distance (f32, bf16, i8, binary), fused assign, e-means trainer (mini-batch EMA, scaling-law recipe, revival, warm start) |
| `fvx-io` | Delta read (full, by version, Change Data Feed), Arrow conversion, sorted Delta write, IVF file writer/reader |
| `fvx-py` (PyO3) | Python module `fabric_vecindex._native`: `train`, `assign_table`, `build_index`, `IvfSearcher` |
| `fabric_vecindex` (existing) | Orchestration, policy, state, notebooks. New backend `native`; falls back to Python if the wheel is missing |

Key libraries: `arrow`, `parquet`, `deltalake` (delta-rs), `object_store` (Azure), `rayon`,
`half` (f16/bf16), `gemm` or `faer` (matrix multiply), `pyo3` + `numpy` (Python bindings),
`memmap2` (IVF file).

### Where it runs

| Table size (rows) | Run in | Why |
|---|---|---|
| Up to ~20M | Fabric Python notebook, 16 to 64 vCores | One process, no Spark start-up or shuffle; cheapest per build |
| ~20M to 1B+ | Spark notebook: driver trains, executors call `assign_table` per partition via `mapInArrow` | Spreads reads, assignment and writes; same Rust kernels |

Both use the same wheel. The Python package chooses based on row count and an admin setting.

## 4. Performance levers

Gains are engineering estimates until Phase 1 benchmarks confirm them, except where marked measured.

| # | Lever | What changes | Expected gain | Risk |
|---|---|---|---|---|
| 1 | Direct Delta read with delta-rs | No Spark, JVM or pandas; Arrow buffers used in place | 2-5x on read + convert for single-node builds | delta-rs feature gaps (see risks) |
| 2 | Streaming batches | Bounded memory (e.g. 256 MB batches); overlap I/O and compute | Builds larger tables on smaller nodes | Low |
| 3 | Fused assign kernel | Blocked GEMM + running arg-max per row; no N x nlist matrix | 1.5-3x over NumPy assign; much less memory | Low |
| 4 | SIMD with runtime dispatch | AVX2 / AVX-512 (and VNNI for int8) chosen at start-up | Part of 3; needed because Fabric node CPU models are not documented | Low |
| 5 | Multithreading | rayon over batches and centroid blocks | Uses all vCores (NumPy BLAS often does not for small blocks) | Low |
| 6 | Native e-means trainer | Per-thread cluster sums (no sort), fused step, warm start | 1.5-3x over the Python trainer (measured baseline: 9.3 s) | Medium: must match quality tests |
| 7 | Train on compressed vectors | Train and assign on bf16 or truncated vectors; clusters only need coarse precision | ~2x less memory bandwidth; truncation cuts maths by D/D' | Validate recall per model |
| 8 | Sorted write, no Z-order | Rows written in cluster_id order; row groups aligned to lists | Removes a full rewrite (often the largest single cost) | Row-group sizing for very small lists |
| 9 | Compressed index vectors | bf16 / int8 / binary codes in the index | 2-32x smaller index; faster scans | Recall loss, offset by rescoring (section 5) |
| 10 | Matryoshka truncation | Keep first D' dims for MRL models | Index and maths shrink by D/D' | Only for MRL-trained models |
| 11 | Memory-mapped IVF file | Search loads only the lists it probes | Start-up in seconds; memory = touched lists | Low |
| 12 | Incremental via CDF | delta-rs reads only changed rows | Partial index cost proportional to new rows | CDF must be enabled |

Expected overall effect for a single-node Lakehouse build of 10M x 1536 (estimate, to be measured
in Phase 1): build time and CU down roughly 3-8x against the Spark + NumPy path, mostly from
levers 1, 3, 8 and 9.

## 5. Lower precision and truncation (like Azure AI Search)

Azure AI Search offers the same family of options on vector fields: scalar (int8) and binary
quantization, rescoring with oversampling against the original vectors, `truncateDimension` for
Matryoshka (MRL) models such as text-embedding-3, narrow types (float16, int8, packed binary),
and dropping the retrievable copy of vectors. Source:
[Choose vector optimization](https://learn.microsoft.com/azure/search/vector-search-how-to-configure-compression-storage)
and [Compress vectors using quantization](https://learn.microsoft.com/azure/search/vector-search-how-to-quantization).

All of these can be done in the Lakehouse, because we own the index format.

### Settings

| Setting (`IndexConfig`) | Values | Default | AI Search equivalent |
|---|---|---|---|
| `vector_codec` | `float32`, `float16`, `bfloat16`, `int8`, `binary` | `bfloat16` | Narrow types / `scalarQuantization` / `binaryQuantization` |
| `truncate_dimension` | `None` or an integer below the model's dimension | `None` | `truncateDimension` |
| `rescore` | `none`, `original` | `original` for `int8` and `binary` | `rescoringOptions.enableRescoring` |
| `oversampling` | float >= 1 | 4 for `int8` (raised from 2 after testing on clustered data), 10 for `binary` | `defaultOversampling` / query `oversampling` |
| `keep_original` | `none`, `source`, `float16_copy` | `source` | `stored` (retrievable copy) |
| `train_codec` | `float32`, `bfloat16` | `bfloat16` | (no equivalent: training precision) |

`keep_original = source` rescoring reads full-precision vectors from the source table by id (no
extra storage, slower). `float16_copy` keeps a half-precision copy beside the codes (2x storage of
the codes, fast rescoring). `none` disables rescoring.

### Rules

1. **Cosine first.** L2-normalise before any encoding. After truncation, normalise again: a
   truncated unit vector is no longer unit length, and cosine would otherwise rank by length too.
2. **Truncation only for MRL models.** For text-embedding-3-small/-large and other MRL models,
   the first dimensions carry most of the meaning. For other models, truncation destroys recall;
   the package refuses it unless `force_truncate=True` and the validation notebook passes.
3. **int8 calibration.** Per-dimension range from the training sample (0.5th to 99.5th percentile,
   like AI Search's percentile range), stored in the index metadata. Queries are scored
   asymmetrically: float query against int8 codes, or int8 x int8 with VNNI when available.
4. **Binary only after validation.** Sign bit per dimension after centring by the per-dimension
   mean; Hamming distance with popcount. AI Search notes it works best above 1024 dimensions and
   for zero-centred embeddings. Always paired with rescoring.
5. **Centroids stay float32.** They are small (nlist x D) and their accuracy drives list choice.
6. **Validation gates every codec.** The validation notebook reports recall@10 for each codec and
   oversampling level on the customer's own data; a codec below `target_recall` is rejected.

### Measured on synthetic data (sandbox, 50k x 1536, exact search, recall@10 against float32)

| Codec | Bytes per vector | Size vs float32 | Recall@10 |
|---|---|---|---|
| bfloat16 | 3,072 | 2x smaller | 0.993 |
| int8 | 1,536 | 4x smaller | 0.920 |
| int8 + rescore, oversampling 2 | 1,536 | 4x smaller | 0.999 |
| binary | 192 | 32x smaller | 0.080 |
| binary + rescore, oversampling 10 | 192 | 32x smaller | 0.297 |

bfloat16 and int8 with rescoring hold recall. Binary failed on this synthetic data (random
Gaussian noise around topic centres, which sign bits capture poorly); published results on real,
zero-centred embeddings are much better, which is exactly why binary is opt-in and gated by the
validation notebook. Truncation was not measured: synthetic vectors are not MRL-trained.

### Index memory, 10M rows

| Layout | Bytes per vector | Memory for 10M rows | Smaller by |
|---|---|---|---|
| float32, 1536 dims | 6,144 | 61.4 GB | 1x |
| bfloat16, 1536 | 3,072 | 30.7 GB | 2x |
| int8, 1536 | 1,536 | 15.4 GB | 4x |
| binary, 1536 | 192 | 1.9 GB | 32x |
| truncate to 512 + int8 | 512 | 5.1 GB | 12x |
| truncate to 512 + binary | 64 | 0.6 GB | 96x |
| float32, 3072 dims (text-embedding-3-large) | 12,288 | 122.9 GB | 1x |
| truncate 3072 to 1024 + int8 | 1,024 | 10.2 GB | 12x |

Smaller codes matter twice: they fit in the memory of a single notebook node (the largest Spark node has 512 GB)
and each probe scans fewer bytes, so search is faster as well as cheaper.

## 6. Search path

1. Normalise (and truncate) the query.
2. Score against the float32 centroids; pick `nprobe` lists (or scale by `effort`).
3. Scan only those lists in the memory-mapped IVF file with the codec's kernel; keep the top
   `k x oversampling` candidates.
4. Rescore candidates with full-precision vectors (`float16_copy` or a source lookup by id) and
   return the top `k`.

Spark SQL search (cluster_id filter on the Delta index table) keeps working for ad hoc queries;
the native searcher is for low-latency or high-volume search from a notebook or a small service.

## 7. Integration with the existing package

* `IndexConfig.backend = "native"`; `auto` picks native when `fabric_vecindex._native` imports.
* New `IndexConfig` fields from section 5; validated in `__post_init__` (for example, binary
  requires `rescore`, truncation requires `model_supports_mrl=True` or `force_truncate`).
* `LakehouseStore.assign_and_write` calls `build_index` on the native path; the Spark path stays
  as the fallback and as the reference implementation in tests.
* State format version 2: adds `codec`, `truncate_dimension`, `int8_scale/offset` location, IVF file
  path and checksum. Version 1 indexes keep working.
* The re-index policy, thresholds, warm start and effort presets are unchanged; health checks read
  vectors through the same codec.

## 8. Build, packaging and security

* Built with `maturin` as an abi3 wheel (one wheel for Python 3.11 and 3.13), `manylinux_2_28`
  x86_64, which matches Fabric's Azure Linux nodes. Installed through a Fabric Environment.
* CPU features detected at run time; a portable build is always included, so no node can crash on
  an unsupported instruction.
* Authentication: the notebook passes a OneLake token from `notebookutils.credentials`; the Rust
  side holds it in memory only. No secrets are written to tables, files or logs.
* Reads only what the notebook identity can read; writes only the index tables and Files/ folder.
* CI: Rust unit tests, property tests (encode/decode, kernels against NumPy), Python tests run
  against both backends, and a benchmark job that fails on regressions.

## 8a. Library choice (decided)

There is no Microsoft Fabric- or OneLake-specific Rust SDK. OneLake speaks the ADLS Gen2 / Blob APIs, and the
libraries the OneLake team helped make OneLake-aware are the right base:

| Library | Role | Decision |
|---|---|---|
| delta-rs (`deltalake`) + `object_store` (`use_fabric_endpoint`) | Delta reads, writes, MERGE, DELETE, CDF on OneLake | **Use** (from Python in Phase 1, from Rust in Phase 3) |
| DuckDB | filtered / sampled / streamed Arrow reads | **Use** (preinstalled in Fabric Python notebooks) |
| Polars | alternative reader | optional |
| Azure SDK for Rust (`azure_storage_blob`, `azure_identity`, GA) | blob-level files only, no Delta | only if the IVF file needs features object_store lacks |
| Sail / LakeSail | Rust Spark replacement outside Fabric | not needed |

**Deletion vectors:** delta-rs cannot write tables that have them. Index tables are created with
`delta.enableDeletionVectors=false`; source tables are only read (preflight flags deletion vectors; reading them
must be confirmed per runtime).

## 9. Phases

**Revision (December 2026).** Phase 1 was re-scoped to get most of the gain with the least new code: keep I/O in
Python (DuckDB → Arrow → NumPy views → Rust kernels; delta-rs Python for writes), put only the maths in Rust.
A pure-Rust I/O crate (`fvx-io`) moves to a later phase and is built only if benchmarks show Python-side Arrow
handling is a bottleneck. The implemented drop covers revised Phase 1 plus the codec part of Phase 3.

| Revised phase | Scope | Status |
|---|---|---|
| 1. Kernels + Python I/O | Rust kernels (normalise, truncate, fused assign, cluster sums, codecs, scoring); `FastLakehouseStore` (DuckDB + delta-rs); sorted single-commit write; `accelerate()`; codecs + rescoring + truncation; Python notebooks 00-05; CI/CD | **implemented**, awaiting first CI run and Fabric benchmarks |
| 2. Fabric validation | Phase 0 checks on a real Lakehouse (auth, deletion vectors, CDF, sizes) + benchmarks in experiments/performance/docs/07 | next |
| 3. Pure-Rust I/O, IVF file | `fvx-io` with delta-rs / object_store crates; memory-mappable IVF in Files/ | only if Phase 2 shows the need |
| 4. Spark scale-out | `mapInArrow` with the same kernels for 50M+ rows | as before |
| 5. Hardening | as before | as before |

Original phase table (kept for reference):


| Phase | Scope | Exit criteria |
|---|---|---|
| 0. Spike (1-2 weeks) | delta-rs read/write on OneLake from a Python notebook: auth, deletion vectors, column mapping, CDF | Reads and writes a real Lakehouse table; gaps documented |
| 1. Kernels (3-4 weeks) | Normalise, encode/decode, fused assign, native e-means, warm start; PyO3 bindings | Results match Python within tolerance; 1.5x+ on assign and train in sandbox benchmarks |
| 2. Native build path (3-4 weeks) | Streaming read, sorted Delta write, IVF file, state v2, notebook switches | Full and partial index on 10M x 1536 in a Python notebook; no OPTIMIZE needed; recall targets met |
| 3. Compression (3 weeks) | bf16, int8, binary codecs; truncation; rescoring; validation notebook sections | Codec report on 3 public embedding sets; defaults confirmed |
| 4. Spark scale-out (2-3 weeks) | `mapInArrow` executor path for 100M+ rows | 100M build completes; CU per row at or below single-node |
| 5. Hardening (2 weeks) | Docs, failure injection, upgrade from v1 state, perf CI | GA checklist in IMPLEMENTATION_PLAN.md passes for the native backend |

## 10. Benchmarks to run

| Dataset | Rows x dims | Model | Notes |
|---|---|---|---|
| Synthetic topics | 1M, 10M x 384 / 1536 | n/a | Throughput and scaling only |
| Public text embeddings | 1M-10M x 1536 | text-embedding-3-small (MRL) | Truncation and int8/binary quality |
| Public text embeddings | 1M x 3072 | text-embedding-3-large (MRL) | Truncate to 1024 / 512 |
| Customer pilot | as available | customer model | Final codec defaults |

Measure for each: build wall time, CU consumed (Fabric capacity metrics app), peak memory, index
size, recall@10 at the tuned nprobe, p50/p95 search latency, and partial-index cost per 1M new rows.
Compare: Python + Spark path (today), native single node, native on Spark, and FAISS IVF in memory.

## 11. Risks and open questions

| Risk | Mitigation |
|---|---|
| delta-rs support for Lakehouse features (deletion vectors, column mapping, V-Order expectations) | Phase 0 spike; fall back to Spark read for unsupported tables; index tables need no V-Order (not read by Power BI) |
| OneLake auth and throttling from a single process | Token refresh hook; bounded concurrency; retry with back-off |
| Binary and truncation recall vary by model | Opt-in, validation-gated, rescoring on by default |
| Unknown CPU models on Fabric nodes | Run-time feature detection with portable fallback |
| Maintenance cost of a second language | Python stays the reference; kernels kept small; shared test suite |
| Native trainer quality drift from FAISS e-means | Quality tests against FAISS on public sets; keep `faiss_emeans` backend selectable |

Open questions: whether to ship the IVF file as the primary search structure (vs Delta only);
whether a small always-on search service is in scope; minimum Fabric runtime to support.
