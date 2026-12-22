# 05 · Deploy and use in Fabric (indexing and search)

## 1. Prerequisites

* A Lakehouse with a Delta table holding an id column and an embedding column (`array<float>` or `array<double>`).
* Recommended: Change Data Feed on the source, so partial indexing sees inserts, updates and deletes:
  `ALTER TABLE docs SET TBLPROPERTIES (delta.enableChangeDataFeed = true)` (Spark SQL, once).
* The two wheels from a GitHub release (or the CI artifact): `fabric_search-*.whl` and `fabric_search_native-*.whl`.
* For writes, supply `DeltaLakehouseStore(..., writer_coordinator=...)` in the notebook setup.
  This is a callable taking the fully qualified sidecar lock-table URI and returning an
  exclusion context manager. It must acquire before entering (or raise `IndexBusyError` if
  busy) and prevent every other writer to the same physical sidecars from entering until exit
  or until the old process is confirmed unable to write. Use the same canonical coordination
  key for aliases and every build, refresh, maintenance, delete and compaction job. Configure
  permissions and scheduling so no Spark job or manual writer can bypass that guard.

  A clock-sorted claim log, a process-only mutex on cloud, a no-op context, and TTL-only lock
  takeover are not safe: Delta writes here cannot be fenced by an expired lock. The store is
  read-only without this coordinator (except the in-memory test backend). No cloud coordinator
  is bundled. The former `<table>_veclock` append-only log is no longer read or written in fast
  mode; do not trim it automatically. First stop all legacy writers and confirm no other store
  uses that object (the Spark store uses the same name for its active pointer).

## 2. Install

1. Lakehouse explorer → Files → new folder `wheels` → upload both wheels (or let the CI deploy job do it).
2. Import the notebooks `00`–`05` of `notebooks/python` (Workspace → Import → Notebook → From this computer).
3. Open each notebook, set the language to **Python** if Fabric did not keep it, and attach the lakehouse as default
   (the install cell reads `/lakehouse/default/Files/wheels`).
4. Python notebooks cannot use Fabric Environments, so every notebook starts with a `%pip install --no-deps` cell
   (a few seconds). `--no-deps` keeps Fabric's own numpy / pandas / deltalake / duckdb / pyarrow.

## 3. Check the environment — notebook 00

Expect:
* `backend: rust`, a native version equal to the wheel version, and the CPU features (`avx2`, `fma`, ...).
  `backend: numpy` means the native module did not load; `native_error` says why (wrong platform, Python, glibc).
* Preflight `ok: true`, the vector dimension, `cdf_enabled: true` (for `CHANGE_MODE="cdf"`), and
  `source_deletion_vectors`. If deletion vectors are on, read doc 08 before building.
* A kernel benchmark on this machine (Rust vs NumPy).

## 4. Parameters (same names in every notebook)

| Parameter | Meaning |
|---|---|
| `WORKSPACE_ID`, `LAKEHOUSE_ID`, `SCHEMA` | where the source table lives (GUIDs recommended; `SCHEMA="dbo"` for schema-enabled lakehouses) |
| `SOURCE_TABLE`, `ID_COLUMN`, `VECTOR_COLUMN` | the table to index (read only) |
| `METRIC` | `cosine` for semantic similarity — every stored and query vector is L2-normalised |
| `BUILD_EFFORT`, `SEARCH_EFFORT`, `WARM_START` | effort presets ([guide 08](../08-effort-presets-and-warm-start.md)) |
| `CHANGE_MODE`, `CHANGE_COLUMN` | `cdf` / `column` / `antijoin` |
| `VECTOR_CODEC`, `KEEP_ORIGINAL`, `OVERSAMPLING`, `TRUNCATE_DIMENSION` | storage and compression (doc 06) |
| `THREADS` | Rust threads (default: all vCores) |
| policy thresholds | see [guide 05](../05-reindex-policy-and-thresholds.md) |

Session size: Python notebooks default to 2 vCores / 16 GB. Uncomment the `%%configure` cell at the top (first cell
run) to use more, e.g. `{"vCores": 8}`; valid sizes and their capacity-unit cost are in the Fabric documentation for
Python notebooks. Rough memory guide: the build holds `memory_budget_bytes` (default 4 GB) of encoded rows before
spilling to local disk, plus one Arrow batch (`batch_rows` × dimension × 4 bytes).

## 5. Build — notebook 01

`mgr.full_index()` trains, assigns, writes `<table>_vecindex_v1` sorted by cluster_id, tunes nprobe and activates.
The printed state includes `layout` (rows, whether it spilled) and `kernels` (`rust` / `numpy`).
Sidecar tables: `<table>_vecindex_v<N>`, `<table>_veccentroids_v<N>`, `<table>_veccodec_v<N>`, `<table>_vecstate`,
`<table>_veclog`. Two versions are kept for rollback.

## 6. Keep it fresh — notebooks 02 and 04

* **02_incremental_index** (schedule every 5–60 min): applies changes since the watermark with the active
  centroids. Until it runs, search already returns new rows through the exact "unindexed" tail.
* **04_maintenance_auto_reindex** (hourly / daily): partial index → health → policy → nothing / raise nprobe /
  full re-index (warm-started when possible) / alert.
* After many partial runs, `store.compact()` merges small files (`zorder=True` also re-sorts by cluster_id).

Schedule only once exclusion across all writers is configured. Use the notebook's Schedule button
or a pipeline Notebook activity (parameters cell is tagged
`parameters`, so pipeline base parameters override it).

## 7. Search — notebook 03

```python
hits = mgr.search(query_embedding, k=10)                  # Delta index + fresh tail -> DataFrame id, score, source
hits = mgr.search(query_embedding, k=10, effort="accurate")  # x2 nprobe for this call
exact = mgr.search_exact(query_embedding, k=10)          # ground truth (full scan, original vectors)

mem = store.load_in_memory()                             # compressed index in RAM
scores, ids = mem.search(query_embeddings, k=10)         # batches of queries; milliseconds each
```
The query must come from the **same embedding model** as the stored vectors. With `TRUNCATE_DIMENSION`, pass the
full query vector — it is truncated and re-normalised for you.

Join results back to your rows with DuckDB or Polars:
```python
import duckdb
ids = tuple(hits["id"])
duckdb.sql(f"SELECT * FROM delta_scan('{store.src}') WHERE CAST(id AS VARCHAR) IN {ids}")
```

## 8. Validate — notebook 05

Part A (synthetic algorithm checks), B (live checks against the deployed index; all must PASS), C (codec and
truncation recall on **your** embeddings), D (Rust vs NumPy speed and agreement on this node).

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `backend: numpy` | wheel without native module, or built for another platform; check `native_error`, reinstall the manylinux x86_64 wheel |
| `Unauthenticated` / 403 from OneLake | identity lacks workspace access; for names with spaces use GUIDs in `tables_uri` |
| `change_mode='cdf' but ... not true` | enable Change Data Feed, or use `CHANGE_MODE="column"` / `"antijoin"` |
| delta-rs error mentioning deletion vectors | see doc 08: purge / disable on the source, or keep that table on the Spark store |
| memory error during build | lower `batch_rows`, lower `memory_budget_bytes` (spills sooner), or a bigger session |
| recall below target | `SEARCH_EFFORT="accurate"`, larger `OVERSAMPLING`, `KEEP_ORIGINAL="float32"`, or a less aggressive codec |
