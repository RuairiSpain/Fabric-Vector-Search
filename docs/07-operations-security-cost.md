# Operations, security and cost

## Scheduling

| Notebook | Suggested schedule | Typical runtime driver |
|---|---|---|
| 02_incremental_index | Every 5-60 min (match your ingestion rate) | Rows since the last run |
| 04_maintenance_auto_reindex | Daily (or every 6 h for fast-changing data) | Sample sizes, plus a full build when triggered |
| 05_validation | After every build, and weekly | 50 exact searches |

Use a Fabric **Data pipeline** with notebook activities to chain 04 then 05 and alert on failure.

## Installing new versions
A tag `v*` makes CI build and test the wheel and publish it as a GitHub release. An optional job, `deploy-fabric`, then
copies it to `Files/wheels/` of a Lakehouse, where the notebooks in `notebooks/python` look for it. No secret is stored in
GitHub. The job has not run yet. To turn it on:

1. Create an app registration or a user-assigned managed identity in Microsoft Entra, with a federated credential for
   `repo:<owner>/<repository>:environment:fabric-dev`.
2. In the Fabric admin portal, allow service principals to use Fabric APIs, for a group that holds this identity.
3. Give the identity *Contributor* on the workspace.
4. In GitHub, create the environment `fabric-dev` with required reviewers, and the **repository** variables
   `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `FABRIC_WORKSPACE_ID` and `FABRIC_LAKEHOUSE_ID`.

## Monitoring
* `<src>_VecLog` / `<src>_veclog`: every build, partial index, health report and decision (JSON).
* `<src>_VecState` / `<src>_vecstate`: version history (nlist, nprobe, watermark, baseline MSE and recall, training recipe, nprobe curve).
* Tail size (rows newer than the watermark) is the main latency risk. If it grows, run 02 more often or use ingest mode.

## Security
* Runs under the identity of the notebook user, or of the workspace identity for scheduled runs.
  Tokens come from the Fabric runtime (`notebookutils.credentials.getToken`) and are never stored.
* Sidecar tables inherit workspace or database permissions. Anyone who can read
  `<src>_VecIndex_vN` can read the (normalised) embeddings, so treat them like the source column.
  Embeddings can leak information about the text they encode.
* Row-level security on the source table is **not** inherited by the sidecar tables. A policy set with
  `enable_row_level_security` closes them, new versions included. If you use a policy of your own, apply an equivalent one to
  `<src>_VecIndex_vN` (each new version needs it; add it after `full_index`). `<src>_VecSearch` and
  `<src>_VecSearchRows` check their hits against the source, so they return only rows the caller can read, sometimes
  fewer than `k`. But anyone who can read the index table itself can read its ids and embeddings.
* Deleted source rows are never returned by search (the search function and the Lakehouse search
  check each hit against the source). Their embeddings stay in the index table until
  `maintain()` removes them; for an erasure request, call `mgr.delete_ids(ids, purge=True)` as
  well as deleting from the source (see "Deletes and retention").
* The Eventhouse store accepts an HTTPS query origin on port 443 only when its exact DNS
  hostname appears in `trusted_hosts=[...]`; platform suffixes and custom token providers do not
  bypass this requirement. Supply the list in operator-controlled notebook code or independently
  protected deployment settings, not from the query URI, pipeline parameters, or untrusted files.
  The cluster-scoped audience is the default. If the Fabric runtime does not support it, explicitly
  enable fallback with `allow_generic_kusto_audience=True` for the approved host only, or use
  `token_audience="kusto"` with the same opt-in to pin the generic audience. Sovereign hosts
  require cluster scope. `store.check_token()` reports the audience used; custom providers are trusted
  code responsible for issuing appropriately scoped tokens. Host approval does not grant database access.
* No data leaves Fabric. The query embedding model (for example Azure OpenAI through
  `ai_embeddings`) is the only external call, and it is yours to configure.

## Cost (capacity units)
* **Storage:** about one extra copy of the vectors (Vector16 in the Eventhouse halves that versus float32), plus tiny centroid tables. Two versions exist briefly during a rebuild.
* **Build:** one pass over the table for assignment, plus training on a bounded sample. e-means needs roughly a tenth of the passes Lloyd k-means needs (per the e-means authors), and FAISS's CPU path is enough.
* **Query:** about `nlist + N·nprobe/nlist + tail` rows scored, instead of `N`. With `nlist = sqrt(N)` that is about `(1 + nprobe)·sqrt(N)`. For example, 10M rows, nlist 4096, nprobe 16: about 43,000 rows scored instead of 10,000,000 (about 230x less work).
* **Ingest mode:** adds `batch_rows x nlist` similarity computations per ingestion batch.

### Eventhouse layout: key-based pruning pending
`EventhouseStore(partition_by_cluster=True)` still creates new index versions with a string
`cluster_key` and a hash partitioning policy. Search uses numeric `cluster_id`
for candidate discovery and after selecting the latest eligible revision. Column presence or
partition policy alone does not verify that the key equals `tostring(cluster_id)` for every
eligible row in the active generation, including newly written rows. If this invariant can be
verified and maintained, a key predicate may be used only to discover candidates; the final probe
test must remain numeric. Reinstall older stored search functions via guarded maintenance or
rebuild to pick up this change. Do not assume extent skipping or a performance gain.

Before enabling future key pruning, collect live evidence:

1. `.show table <src>_VecIndex_vN extents | summarize extents = count(), rows = sum(RowCount)` and,
   for the partitioned layout, `.show table <src>_VecIndex_vN policy partitioning` and
   `.show database extents partitioning statistics` until the table is fully partitioned.
2. Run the same 50 queries on both layouts, each preceded by `set query_results_cache_max_age = 0s;`.
3. Compare `TotalCpu`, `ExtentsScanned`/`TotalExtents` and `MemoryPeak` from
   `.show queries | where StartedOn > ago(1h) and Text has "_VecSearch" | project Duration, TotalCpu, ScannedExtentsStatistics, MemoryPeak`.
4. Record scanned bytes and p50/p95 latency, cold and warm, and compare candidate IDs, final results
   and recall (`mgr.validate()`) on the same generation, tail size and probes. Include documents
   whose latest revision moved out of a probed cluster.

### Duplicate index rows (Eventhouse)
A re-ingested source row, or an ingest-mode update policy overlapping a scheduled partial index,
can leave two index rows for one ID. Search resolves them by source ingestion time before
applying the final IVF probe filter. `maintain()` compacts only revisions at or below the active
checkpoint. It checks the copy command and confirms exactly one marked replacement per ID
before deleting originals. A failed or partially visible copy leaves the originals in place.
One pass uses a fixed cutoff and defaults to at most 10 batches of 5,000 IDs. It counts a batch
in `duplicate_ids_compacted` only after checking that originals in that scope are gone and the
marked replacements remain. Failed or unconfirmed deletes stop the pass; another run may be needed.

### Lakehouse search cost
Each Lakehouse search runs a Delta version check on the source (`DESCRIBE HISTORY`) and one
scoring job over the probed lists and the unindexed tail together. The change feed read for the
tail is cached in Spark memory until replaced by a new change window or until the watermark catches up.
`SparkLakehouseStore(source_version_cache_seconds=30)` skips the version check for that long, at the
cost of rows committed in that window not being searchable until the next check. For low-latency
use, load the index in memory (`load_in_memory()`) or use `DeltaLakehouseStore`.

## One job at a time (lease)
* `full_index`, `incremental_index` and `maintain` take a lease first: a row in `<src>_VecLock`
  (Eventhouse) or `<src>_veclock` (Lakehouse, written with a Delta MERGE).
  `DeltaLakehouseStore` uses the `writer_coordinator` you give it instead. If another job holds it, the call raises `IndexBusyError` without proceeding; notebook 02 prints "skipped" and the
  next scheduled run picks up the rows.
* The lease expires `VectorIndexManager(lock_ttl_minutes=240)` after its last renewal. A running job
  renews it in the background every quarter of that time, so builds may run longer than the TTL. A
  job that crashed blocks others for at most the TTL; a job that hangs without exiting keeps the
  lease until its process ends.
* Lakehouse publishes the active pointer conditionally in the same Delta transaction as its lease
  check. Writes to separate sidecar tables are not covered by that transaction. Do not resume a
  job after it expires, or mix new and older maintenance clients.
* The Eventhouse lease and per-step state checks are advisory, not compare-and-swap. An expired
  owner can race a successor between its last check and a management command. Keep one external
  scheduler per source and prevent overlapping writers and manual DDL. Do not allow a timed-out job to continue while starting a successor.

## Deletes and retention
* Lakehouse CDF tail search suppresses deletes and non-scoreable revisions before ranking, and
  the next partial index removes their sidecar rows. In column and antijoin mode, search checks
  that each hit still exists in the source (one extra Spark job per search) and refills the top k.
  In-memory indexes and sidecar tables you read yourself still hold deleted rows until you reconcile
  missing IDs explicitly or rebuild. Maintain a non-null, monotonically advancing change column
  for every edit in column mode. Antijoin cannot see changes to existing IDs.
* `maintain()` removes index rows whose id is gone from the source (`.delete` in the Eventhouse,
  MERGE delete in the Lakehouse) and logs how many.
* `mgr.delete_ids(ids, purge=False)` removes specific ids from every index version right away.
  With `purge=True` the Eventhouse uses `.purge` (hard delete; needs the Database Admin role and
  runs asynchronously); in the Lakehouse, run `VACUUM` on the index table afterwards so the old
  Parquet files are removed.
* Eventhouse: when the source table has its own retention policy, new index tables get the same
  soft-delete period, so expired rows also leave the index.

## Failure handling
* A failure before cutover leaves the previous version active. New versions are allocated above
  existing tables, including leftovers from failed builds; active tables are not recreated.
* If Eventhouse fails during cutover, keep both versions and retry maintenance. A pending
  `<src>_VecState` record lets the next writer repeat the idempotent steps. If active state changed
  independently, recovery fails closed: stop all writers and have an operator reconcile the
  journal, function definitions, version tables and active state before resuming. A failed
  cleanup of the old policy may incur extra ingestion work until the old table is dropped.
* Assignment failures leave the watermark unchanged, so the next run retries the same range.
  Eventhouse sets invalid vectors (wrong length, not finite, zero for cosine) aside: it removes the
  ID's older index rows, warns, and logs `invalid_vectors_skipped`. Ingest a corrected row to index
  it. More than 100 rows and 10% of a batch still stops the job, since that usually means that the
  embedding dimension changed.
  Eventhouse checks the number of visible rows marked by the replay batch; this does not
  validate vector content or repair gaps before an existing watermark. Rebuild an index if it
  previously advanced through a missed update-policy batch.
* Lakehouse CDF: if the change feed for the watermark range has been vacuumed, the partial index
  rebuilds the index instead of failing on every run.
* Eventhouse writes go in batches of `EventhouseStore(write_batch_rows=5_000_000)` rows, each with
  a fresh token, so long builds do not fail on token expiry.
* Eventhouse historical rollback fails closed. A checkpoint, row count, or surviving row does not
  prove retained ID/revision coverage. Use a fresh `full_index` build from a reconciled source.
  Preserve `<src>_VecState`: it records which versions were published. An interrupted historical
  cutover requires operator reconciliation of the journal, functions and pointer. Do not vacuum
  or purge to clear a journal.
