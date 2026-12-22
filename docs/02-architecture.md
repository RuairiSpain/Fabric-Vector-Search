# Architecture

## Components

The SDK is a library. It runs inside your agent, app or notebook and talks to the Eventhouse directly, so there is no
search service to run. The box of the hosted agent shows the code that does it.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 640, "subGraphTitleMargin": {"top": 4, "bottom": 22}, "nodeSpacing": 30, "rankSpacing": 40}, "themeVariables": {"lineColor": "#7a8494"}}}%%
flowchart TB
    user(["User"]) -->|signs in| app["<b>Your app</b><br/>checks the sign-in"]
    app -->|"question, user id"| gateway

    subgraph foundry["Microsoft Foundry project"]
        gateway["<b>Agent endpoint</b><br/>checks that the app may name the user"]
        gateway ---> agent
        subgraph agent["Hosted agent: your container, signed in as the agent identity"]
            imports["<b># 1. import the SDK</b><br/>from azure.ai.agentserver.core import get_request_context<br/>from azure.identity import DefaultAzureCredential<br/>from fabric_search.aio import KnowledgeBaseClient<br/>from fabric_search.identity import trust_kusto_hosts"]
            client["<b># 2. create one client when the container starts</b><br/>trust_kusto_hosts(EVENTHOUSE_HOST)<br/>knowledge = KnowledgeBaseClient(<br/>&nbsp;&nbsp;&nbsp;&nbsp;f'https://{EVENTHOUSE_HOST}', 'support', DefaultAzureCredential(),<br/>&nbsp;&nbsp;&nbsp;&nbsp;database='VectorsDB', require_user_identity=True)"]
            search["<b># 3. search for the user of each request</b><br/>result = await knowledge.retrieve(<br/>&nbsp;&nbsp;&nbsp;&nbsp;question, user_id=get_request_context().user_id)"]
            imports --> client --> search
        end
        mcpagent["<b>Or: an agent<br/>with an MCP tool</b><br/>its model writes<br/>the KQL"]
        models["<b>Model deployments</b><br/>embeddings, chat"]
    end
    msgraph["<b>Microsoft Graph</b><br/>groups of the user"]

    subgraph fabric["Microsoft Fabric workspace"]
        mcpserver["<b>Eventhouse MCP server</b><br/>Microsoft, preview<br/>does not use this SDK"]
        endpoint["<b>Eventhouse query endpoint</b><br/>https://&lt;id&gt;.kusto.fabric.microsoft.com"]
        db[("<b>KQL database</b><br/>documents<br/>e-means vector index<br/>index definitions")]
        job["<b>Notebook or job</b><br/>SearchIndexClient.build_index()"]
        lake[("<b>Lakehouse</b><br/>tables, files")]
        endpoint --> db
        endpoint ~~~ job
        job ~~~ lake
        job -->|"new table,<br/>then swap"| endpoint
        lake --> job
        mcpserver -.-> endpoint
    end
    search =====>|"KQL over HTTPS,<br/>Entra token"| endpoint
    mcpagent -...->|MCP| mcpserver
    search --> msgraph
    search -->|embeds the question| models

    classDef code fill:#f6f8fa,stroke:#6e7781,color:#1f2328,text-align:left,font-family:monospace,font-size:13px
    classDef foundryNode fill:#eef2ff,stroke:#6366f1,color:#312e81
    classDef fabricNode fill:#e6f6f3,stroke:#0f766e,color:#134e4a
    classDef other fill:#fff8ec,stroke:#b45309,color:#451a03
    class imports,client,search code
    class gateway,models,mcpagent foundryNode
    class mcpserver,endpoint,db,job,lake fabricNode
    class user,app,msgraph other
    style foundry fill:#fafbff,stroke:#6366f1,color:#312e81
    style agent fill:#ffffff,stroke:#6366f1,color:#312e81
    style fabric fill:#f7fcfb,stroke:#0f766e,color:#134e4a
```

| Part | What it does |
|---|---|
| **Your app** | Signs the user in, then calls the agent with its own identity and names the user in `x-ms-user-identity`. |
| **Hosted agent** | Your container. It imports `fabric_search` and searches as the agent identity, or as the user with a token that the app forwards. |
| **Microsoft Graph** | Returns the groups of the user. Not needed when the app passes `group_ids=`. |
| **Model deployments** | Embed the question, and write the answer if you ask for one. `build_index` embeds the documents with the same model. |
| **Eventhouse query endpoint** | The only Fabric address that a search calls. It checks the Entra token, the role on the database and row-level security. |
| **KQL database** | Holds the documents, the vector index, saved embeddings and the index definitions (`FvsRegistry`). |
| **Notebook or job** | Runs `build_index`: reads the source, embeds changed text, fills a new table and swaps it in. With Spark it also trains the vector index. |
| **Eventhouse MCP server** | Microsoft's own way for an agent to query the Eventhouse. It bypasses this SDK and its permission filter: see [MCP from Foundry](search/07-foundry-hosted-agent.md#mcp-from-foundry). |

An agent that needs documents instead of an answer calls `SearchClient.search(question, user_id=...)` in step 3. The
complete agent is in [samples/foundry_hosted_agent](../samples/foundry_hosted_agent). It has been run locally with a
simulated Eventhouse, not in Foundry.

The rest of this page describes the vector index.

## Building blocks

```
              +--------------------- your existing table (unchanged) ---------------------+
              |  id | ... | embedding                                                     |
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
| `builtin_emeans` | FAISS is not installed, and for warm starts. A NumPy implementation of the same EMA update, cosine step decay, dead-cluster revival and closing mean. |
| `faiss_kmeans`, `numpy_lloyd` | Baselines, used by validation only. |

Both choose the batch size and the first step from the scaling laws that the authors fitted. The built-in version uses the
laws that FAISS has on its main branch since 8 December 2026. FAISS 1.16.1, the newest release at that time, still has the
earlier ones, so the two can train slightly different clusters from the same data.

GPU capacity is not required. Training uses a bounded sample, and assignment is a matrix
multiply per Spark partition.
