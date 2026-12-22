# Architecture

## Building blocks

```
              +--------------------- your existing table (unchanged) ---------------------+
              |  id | ... | embedding                                                      |
              +-------------------------------+-------------------------------------------+
                                              |
         full index (01) / partial index (02) |  sample -> normalise -> e-means -> assign (Spark executors)
                                              v
+----------------------------+   +-----------------------------+   +---------------------------+
| <src>_VecCentroids_vN      |   | <src>_VecIndex_vN           |   | <src>_VecState / _VecLog  |
| cluster_id, centroid       |   | id, cluster_id, embedding,  |   | active version, nprobe,   |
| (unit vectors for cosine)  |   | indexed_at                  |   | watermark, baselines,     |
+----------------------------+   +-----------------------------+   | health and decisions      |
                                                                   +---------------------------+
search(q, k, nprobe):
  1. normalise q (cosine)
  2. score q against centroids, take the nprobe best lists              (nlist comparisons)
  3. score q against rows in those lists only                           (~ N * nprobe / nlist rows)
  4. score q against rows newer than the watermark (the exact "tail")   (fresh data, small)
  5. merge, de-duplicate by id, return top k
```

Lakehouse names are lower case (`<src>_vecindex_vN`, `<src>_veccentroids_vN`, `<src>_vecstate`,
`<src>_veclog`).

## Index lifecycle

| Operation | Notebook | What it does | Retrains? |
|---|---|---|---|
| Full index | 01 | Freezes watermark W. Trains e-means on a sample. Assigns **all** rows up to W into a **new version** table, tunes nprobe, and activates. | Yes |
| Partial index | 02 | Assigns rows in (watermark, now - lag] to the **active** centroids and appends or merges them. Advances the watermark. | No |
| Maintain | 04 | Partial index, then health check, then the policy decides: nothing, raise nprobe, re-index, or alert. | Only if the policy decides |
| Search | 03 / KQL | Index lists + exact tail, merged. | No |

### Versioning and publication
Each full index writes new `_vN` tables while the previous version keeps serving queries.

* **Eventhouse:** a `publishing` record in `<src>_VecState` describes the cutover before any
  search function changes. The next maintenance job holding the lease resumes the recorded
  cutover if interrupted. `<src>_VecSearch` is replaced by one DDL command, but the search-rows
  function, update policy and active state are separate commands. They can temporarily disagree.
* **Lakehouse:** the active pointer and lease are stored on one Delta row in `<src>_veclock`.
  A conditional Delta update checks the expected state and live lease owner in the same
  transaction that publishes the pointer. `<src>_vecstate` remains the history table. New code
  reads legacy history until it first acquires and seeds the lease row; upgrade all writers
  together while jobs are stopped. A search can still use a cached pointer.

`keep_versions` (default 2) counts published versions, the active one included. After a rebuild
the manager drops older ones. On the Eventhouse it drops only versions that were published once,
while it holds the lease and no cutover is pending; tables of a failed build stay until you drop
them. Historical versions are not reactivated on the Eventhouse, because the state has a checkpoint
and counters, not a manifest of the IDs and revisions a version covered: run `full_index` instead.
Builds allocate above state history and existing tables, so keep the state history.

### Freshness: the exact tail
When tail search is enabled, supported changes after the watermark are searched exactly.
Partial indexing keeps the tail small, which keeps queries fast.

| Store | How tail rows are found |
|---|---|
| Eventhouse | `ingestion_time() > watermark` (needs the table's IngestionTime policy, which is on by default) |
| Lakehouse, `cdf` | Delta Change Data Feed after the watermark's table version (inserts, updates, deletes) |
| Lakehouse, `column` | `change_column > watermark` |
| Lakehouse, `antijoin` | No tail. Rows become searchable after the next partial index. |

Spark and Fast Lakehouse CDF use one pinned `(watermark, source version]` interval. IDs whose
latest revision is deleted or no longer scoreable still suppress the old IVF candidates before
top-k. Partial indexing removes those rows before publishing the new watermark. Overwriting the
source records a delete and an insert per ID in one commit; that counts as an update. Several new
rows for the same ID in one commit have no order: the ID is left out of search and of the index,
with a warning, until a later commit writes one row for it (the Spark store also logs
`duplicate_ids_skipped`). Use stable, non-null unique IDs; ID-changing updates are not supported (delete and insert using distinct IDs).
For cosine, finite nonzero float32 vectors use the same scale-safe normalization in both
assignment and exact-tail scoring, including subnormal vectors and large finite components.
Column mode relies on a correctly maintained change column and cannot identify physical deletes
through that predicate; antijoin mode detects membership only and cannot detect edits to existing
IDs. `include_tail=False` searches the sidecar only, not the live source.

### Ingest-time assignment (Eventhouse, optional)
With `ASSIGN_MODE="ingest"`, an **update policy** on `<src>_VecIndex_vN` runs `<src>_VecAssign_vN()`
on every ingested batch. It cross-joins the batch with the centroids and keeps the most similar
cluster. Cost per batch is `rows x nlist` similarity computations, so use it when `nlist <= 4096`.
The update policy is nontransactional. The partial-index notebook reassigns the complete
uncheckpointed range and checks that its assignment batch is visible before advancing the
watermark. Failed or not-yet-visible batches leave the checkpoint unchanged. Replays can create
duplicates and still require source retention to cover the replay.

Eventhouse orders revisions by source `ingestion_time()`, not copy or assignment time. This
timestamp is approximate and is not a business revision number. A full build or replay refuses
to publish if a source vector lacks an ingestion timestamp or distinct latest vectors for an
ID share a timestamp. The search tail omits ambiguous IDs rather than returning an arbitrary
vector. Replay also stops when a latest vector cannot be assigned. Correct the affected source
vectors before retrying. Existing generations without
source revision metadata require `full_index()` before resuming partial indexing or compaction.
Rollback to such a legacy generation is allowed only if it has no duplicate IDs; it serves
with its saved checkpoint and exact tail until rebuilt.

## Sizing defaults

| Setting | Default | Notes |
|---|---|---|
| `nlist` (clusters) | `sqrt(N)` rounded to a power of 2, between 16 and 65,536 | For more than ~10M rows, `nlist_factor = 2-4` keeps lists small. |
| Training sample | `256 x nlist` rows (the FAISS default), capped at 2 GB of vectors | Larger samples rarely improve the clusters. |
| `nepochs` | 5 (`build_effort="balanced"`) | The FAISS e-means default. The authors report this typically beats Lloyd at convergence. See [08-effort-presets-and-warm-start.md](08-effort-presets-and-warm-start.md). |
| Re-index training | Warm start, 3 passes | Starts from the previous centroids when they still fit the data. |
| `nprobe` | Auto: the smallest power of 2 that reaches recall@10 >= 0.95 (`search_effort="balanced"`) on a held-out sample | Stored in the state. Overridable per query, or scaled with `effort=`. |
| Watermark lag | 5 minutes | Avoids racing with in-flight ingestion. |

## Training backends

| Backend | When it is used |
|---|---|
| `faiss_emeans` | FAISS >= 1.16 is installed. `NumpyEmeans` on CPU, with `spherical=True` for cosine. |
| `builtin_emeans` | FAISS is not installed. A NumPy implementation of the same EMA update, scaling-law recipe, cosine step decay, dead-cluster revival and closing mean. |
| `faiss_kmeans`, `numpy_lloyd` | Baselines, used by validation only. |

GPU capacity is not required. Training uses a bounded sample, and assignment is a matrix
multiply per Spark partition.
