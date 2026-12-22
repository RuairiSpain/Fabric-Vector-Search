# Quickstart: Lakehouse

## Prerequisites
* A Delta table with an id column and an `array<float>` (or `array<double>`) embedding column.
* At least 50,000 rows. `full_index` refuses a smaller table, because exact search is fast enough for it;
  `full_index(force=True)` builds anyway.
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
   `cluster_id`), `docs_veccentroids_v1`, `docs_vecstate`, `docs_veclog` and `docs_veclock`.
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

## Without Spark

`DeltaLakehouseStore` does the same work in a Fabric Python notebook, with delta-rs and DuckDB on one machine. It has not
been run on Fabric yet.

1. Upload the wheel to `Files/wheels/` of the Lakehouse, import the notebooks of `notebooks/python`, and attach the
   Lakehouse to them.
2. Run `00_setup_and_check`. It installs the wheel and checks the source table.
3. Set `WRITER_COORDINATOR` (see below), then follow the steps above with these notebooks.

```python
from fabric_search.indexing import DeltaLakehouseStore, DeltaStoreConfig, IndexConfig, VectorIndexManager, tables_uri

store = DeltaLakehouseStore(tables_uri("<workspace-id>", "<lakehouse-id>"), "docs", "id", "embedding",
                            config=DeltaStoreConfig(vector_codec="bfloat16"), writer_coordinator=coordinate_writer)
mgr = VectorIndexManager(store, IndexConfig())
mgr.full_index()
hits = mgr.search(query_vector, k=10)
```

- **Writer coordinator.** Without one, the store can search but not build: `full_index`, `incremental_index` and
  `maintain` raise an error. You supply a function that takes the address of a lock table and returns a context manager.
  Entering it must raise `IndexBusyError` while another job writes. It must not let a second writer in for as long as the
  first one could still write, so a lock that expires by itself is not enough. The package does not include one.
- **Vector codec.** `bfloat16` (default) takes 2 bytes per dimension, `int8` 1 byte and `binary` 1 bit. The last two work
  with cosine only, and keep a `bfloat16` copy to rescore the best candidates.
- **Deletion vectors.** delta-rs cannot write to tables that use them, so do not turn them on for the index tables.
  `00_setup_and_check` reports whether the source table uses them.

## Removing it
`DROP TABLE` the `docs_vec*` tables.
