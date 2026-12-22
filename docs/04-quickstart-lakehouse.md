# Quickstart: Lakehouse

## Prerequisites
* A Delta table with an id column and an `array<float>` (or `array<double>`) embedding column.
* Recommended: turn on the Delta Change Data Feed, so partial indexing also handles updates
  and deletes:
  ```sql
  ALTER TABLE docs SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
  ```
  If you can't, use `CHANGE_MODE="column"` with a monotonically increasing column such as
  `modified_at`, or `CHANGE_MODE="antijoin"` (works everywhere, costs a join per run).
* A Fabric Environment with the wheel and, optionally, `faiss-cpu>=1.16`.

## Steps
1. In `01_full_index` set `STORE="lakehouse"`, `SOURCE_TABLE="docs"`, `ID_COLUMN`,
   `VECTOR_COLUMN` and `CHANGE_MODE`, then run it. It creates `docs_vecindex_v1` (Z-ordered by
   `cluster_id`), `docs_veccentroids_v1`, `docs_vecstate` and `docs_veclog`.
2. Run `05_validation`.
3. Search:
   ```python
   hits = mgr.search(query_vector, k=10)      # Spark: reads only the files for the probed lists, plus the CDF tail
   mem = store.load_in_memory()               # optional: loads the index into the session
   scores, ids = mem.search(query_vectors, k=10)   # millisecond-scale batch search (FAISS IVF if installed)
   ```
4. Schedule `02_incremental_index` (for example every 15 minutes) and `04_maintenance_auto_reindex` (daily).

## Which search mode?

| Mode | Latency | Use for |
|---|---|---|
| `mgr.search` (Spark) | Seconds (Spark job overhead) | Ad hoc queries, always-fresh results, tables too big for memory |
| `store.load_in_memory()` | Milliseconds per query after load | Batch scoring, similarity joins, deduplication, evaluation loops |

Memory for in-memory mode is roughly `rows x dim x 4` bytes. For example, 1M x 1536 is about 6 GB.

## Removing it
`DROP TABLE` the `docs_vec*` tables.
