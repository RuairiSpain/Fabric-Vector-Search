# Quickstart: Eventhouse

## Prerequisites
* A KQL database with a table holding an id column and a **dynamic** embedding column. For
  example, the `Wiki` table from Microsoft's *Use an eventhouse as a vector database* tutorial.
* At least 50,000 rows. `full_index` refuses a smaller table, because exact search is fast enough for it;
  `full_index(force=True)` builds anyway.
* Recommended: the Vector16 encoding on the embedding column. It stores bfloat16 values, cuts
  storage by 4x and speeds up `series_cosine_similarity`. It only applies to newly ingested data:
  ```kusto
  .alter column Wiki.content_vector policy encoding type='Vector16'
  ```
* A Fabric Spark notebook with the wheel and `azure-kusto-data` installed. The Kusto Spark
  connector is built into Fabric.
* Permissions: **Admin** on the database (to create tables and functions and alter policies),
  or a database admin runs `kql/eventhouse_objects_example.kql` once.

## Steps
1. Open `01_full_index` and set:
   ```python
   STORE = "eventhouse"; SOURCE_TABLE = "Wiki"; ID_COLUMN = "id"; VECTOR_COLUMN = "content_vector"
   KUSTO_URI = "<Query URI from the Eventhouse overview page>"; KUSTO_DATABASE = "<db>"
   ```
   In the notebook's **setup cell**, set `TRUSTED_KUSTO_HOSTS` to the exact approved query hostname
   (without `https://`, a port, or a path). Do this in an operator-controlled cell in each Eventhouse
   notebook, not by parsing the pipeline-supplied `KUSTO_URI`. See [identity settings](07-operations-security-cost.md#security).
2. Run it. It creates `Wiki_VecState`, `Wiki_VecLog`, `Wiki_VecLock`, `Wiki_VecIndex_v1`,
   `Wiki_VecCentroids_v1`, `Wiki_VecSearch`, `Wiki_VecSearchRows` and `Wiki_VecSearchExact`.
3. Run `05_validation`.
4. Search in KQL:
   ```kusto
   let model_endpoint = 'https://<resource>.openai.azure.com/openai/deployments/text-embedding-ada-002/embeddings?api-version=2024-10-21;impersonate';
   let q = toscalar(evaluate ai_embeddings("most difficult gymnastics moves in the olympics", model_endpoint));
   Wiki_VecSearchRows(q, 10)
   ```
5. Keep it fresh with **one** of these:
   * Schedule `02_incremental_index` every 5-60 minutes (`ASSIGN_MODE="scheduled"`, the default), or
   * set `ASSIGN_MODE="ingest"` and re-run `01_full_index`. An update policy then assigns new rows
     at ingestion. Still schedule 02 hourly to replay and verify assignment before advancing the watermark.
6. Schedule `04_maintenance_auto_reindex` daily.

## Tuning
* More recall: `Wiki_VecSearch(q, 10, 32)` per query, or set `cfg.target_recall = 0.98` and rebuild.
* Lower latency: lower `nprobe` (check recall in 05 first), or run 02 more often so the tail stays small.
* Very large tables: set `cfg.nlist_factor = 2` (or 4) for smaller lists.

## Removing it
Each rebuild adds a version: drop `_v2`, `_v3` and so on as well.
```kusto
.drop function Wiki_VecSearch ifexists
.drop function Wiki_VecSearchRows ifexists
.drop function Wiki_VecSearchExact ifexists
.drop table Wiki_VecIndex_v1 ifexists
.drop table Wiki_VecCentroids_v1 ifexists
.drop function Wiki_VecAssign_v1 ifexists
.drop table Wiki_VecState ifexists
.drop table Wiki_VecLog ifexists
.drop table Wiki_VecLock ifexists
```
