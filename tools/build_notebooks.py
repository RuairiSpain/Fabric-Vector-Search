"""Generates the Fabric notebooks in ../notebooks (plain nbformat-4 JSON, importable into Fabric)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks")


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s, tags=None):
    c = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
    if tags: c["metadata"]["tags"] = tags
    return c


def nb(cells):
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"name": "synapse_pyspark", "display_name": "Synapse PySpark"},
                         "language_info": {"name": "python"}}}


INSTALL = md("""
### Install
Recommended: add `fabric_vecindex-0.2.1-py3-none-any.whl`, `faiss-cpu>=1.16` and `azure-kusto-data`
to a **Fabric Environment** and attach it to this notebook (installs once, also on executors).
For a quick trial, run the cell below instead (session-scoped install).
""")
INSTALL_CODE = code("""
# %pip install /lakehouse/default/Files/fabric_vecindex/fabric_vecindex-0.2.1-py3-none-any.whl "faiss-cpu>=1.16" azure-kusto-data
""")

PARAMS = code('''
# ---------------- parameters (Fabric: this cell is tagged "parameters" for pipeline runs) ----------------
STORE = "lakehouse"              # "lakehouse" or "eventhouse"
SOURCE_TABLE = "docs"            # existing table holding your embeddings (never modified)
ID_COLUMN = "id"                 # unique row id
VECTOR_COLUMN = "embedding"      # Lakehouse: array<float>; Eventhouse: dynamic (Vector16 recommended)
METRIC = "cosine"                # "cosine" for semantic similarity (vectors are L2-normalised), or "euclidean"
BUILD_EFFORT = "balanced"        # "fast" | "balanced" | "accurate"  (like AI Search efConstruction)
SEARCH_EFFORT = "balanced"       # "fast" | "balanced" | "accurate"  (like AI Search efSearch)
WARM_START = True                # re-index starts from the previous centroids when they still fit

# Eventhouse only
KUSTO_URI = "https://<eventhouse-query-uri>.kusto.fabric.microsoft.com"
KUSTO_DATABASE = "<kql-database>"
ASSIGN_MODE = "scheduled"        # "scheduled" (notebook assigns new rows) or "ingest" (update policy assigns on ingestion)

# Lakehouse only
CHANGE_MODE = "cdf"              # "cdf" (Delta Change Data Feed), "column" (monotonic column) or "antijoin"
CHANGE_COLUMN = None             # e.g. "modified_at" when CHANGE_MODE = "column"

# Re-index policy (admin thresholds) - see docs/05-reindex-policy-and-thresholds.md
POLICY_MODE = "auto"             # "auto" re-indexes, "recommend" only logs an alert, "off"
MSE_RATIO_MAX = 1.20
NEW_ROWS_FRACTION_MAX = 0.50
RECALL_MIN = 0.90
IMBALANCE_MAX = 3.0
MAX_INDEX_AGE_DAYS = 30
MIN_HOURS_BETWEEN_REINDEX = 12
''', tags=["parameters"])

SETUP = code('''
from fabric_search._indexing import IndexConfig, ReindexPolicy
from fabric_search._indexing.manager import VectorIndexManager

# Operator configuration: edit in the notebook, not in pipeline parameters.
TRUSTED_KUSTO_HOSTS = ("<eventhouse-query-host>.kusto.fabric.microsoft.com",)
ALLOW_GENERIC_KUSTO_AUDIENCE = False   # opt in only if cluster-scoped identity is unsupported

def make_store():
    if STORE == "eventhouse":
        from fabric_search._indexing.stores.eventhouse import EventhouseStore
        s = EventhouseStore(spark, KUSTO_URI, KUSTO_DATABASE, SOURCE_TABLE, ID_COLUMN, VECTOR_COLUMN,
                            metric=METRIC, assign_mode=ASSIGN_MODE, trusted_hosts=TRUSTED_KUSTO_HOSTS,
                            allow_generic_kusto_audience=ALLOW_GENERIC_KUSTO_AUDIENCE)
        s.setup()                      # idempotent: state/log/lease tables + exact-search function
        return s
    from fabric_search._indexing.stores.spark_lakehouse import LakehouseStore
    return LakehouseStore(spark, SOURCE_TABLE, ID_COLUMN, VECTOR_COLUMN, metric=METRIC,
                          change_mode=CHANGE_MODE, change_column=CHANGE_COLUMN)

cfg = IndexConfig(metric=METRIC, build_effort=BUILD_EFFORT, search_effort=SEARCH_EFFORT, warm_start=WARM_START)
policy = ReindexPolicy(mode=POLICY_MODE, mse_ratio_max=MSE_RATIO_MAX, new_rows_fraction_max=NEW_ROWS_FRACTION_MAX,
                       recall_min=RECALL_MIN, imbalance_max=IMBALANCE_MAX, max_index_age_days=MAX_INDEX_AGE_DAYS,
                       min_hours_between_reindex=MIN_HOURS_BETWEEN_REINDEX)
store = make_store()
mgr = VectorIndexManager(store, cfg, policy)
''')

books = {}

books["01_full_index.ipynb"] = nb([
    md("""
# 01 · Full index
Builds a **new index version** from every row in the source table and swaps search over to it.
Run once to create the index, and again whenever you want a clean rebuild (the maintenance notebook
does this automatically when the policy says the index has drifted).

What happens:
1. Freeze a watermark (rows after it are still searchable through the exact "tail").
2. Sample rows, **L2-normalise them for cosine**, train centroids with **e-means** (FAISS 1.16+, or the built-in fallback).
3. Assign every row to its nearest centroid on the Spark executors and write the sidecar index table.
4. Auto-tune `nprobe` on a held-out sample to reach the recall target (default 0.95 @10).
5. Activate the version atomically; keep the previous one for rollback.
"""), INSTALL, INSTALL_CODE, PARAMS, SETUP,
    md("Effort presets (like AI Search efConstruction / efSearch): `IndexConfig(metric=METRIC, build_effort=\"fast\"|\"balanced\"|\"accurate\", search_effort=...)`. "
       "Explicit values win over presets: `nlist`, `nprobe`, `target_recall`, `nepochs`, `max_points_per_centroid`, `warm_start`, `backend` (`auto`, `faiss_emeans`, `builtin_emeans`, `faiss_kmeans`). "
       "See docs/08-effort-presets-and-warm-start.md."),
    code("""
state = mgr.full_index(reason="initial build")
print(state.to_json())
"""),
    md("### nprobe tuning curve (recall vs. share of rows scanned)"),
    code("""
import pandas as pd
display(pd.DataFrame(state.extra.get("nprobe_curve", [])))
"""),
])

books["02_incremental_index.ipynb"] = nb([
    md("""
# 02 · Partial (incremental) index
Indexes only rows that arrived since the last watermark, using the **active centroids** (no retraining).
Schedule this every 5–60 minutes (Fabric notebook schedule or a pipeline).

* Rows not yet indexed are **still found**: search scans them exactly (the "unindexed" tail).
* Eventhouse `ASSIGN_MODE="ingest"`: an update policy assigns rows at ingestion; this notebook then only
  closes the small gap around activation and advances the watermark.
* Lakehouse `CHANGE_MODE="cdf"`: inserts, updates **and deletes** are applied with MERGE.
* Only one job (build, partial index or maintenance) runs at a time per table. If another job holds
  the lease, this run skips and the next scheduled run picks up the rows.
* If the change feed can no longer be read (vacuumed history), the run rebuilds the index instead.
"""), INSTALL, INSTALL_CODE, PARAMS, SETUP,
    code("""
from fabric_search._indexing.stores.base import IndexBusyError
try:
    rows = mgr.incremental_index()
    print(f"indexed {rows:,} new/changed rows")
except IndexBusyError as e:
    print("skipped:", e)
"""),
])

books["03_search.ipynb"] = nb([
    md("""
# 03 · Search
Semantic similarity search over the index. For `METRIC="cosine"` the query is L2-normalised automatically,
so scores are cosine similarities (higher = more similar).
"""), INSTALL, INSTALL_CODE, PARAMS, SETUP,
    md("### 1. Get a query embedding\nUse the same embedding model that produced the stored vectors. Here we reuse a stored vector as a demo query."),
    code("""
ids, vecs = store.sample_source(1)
query = vecs[0]
"""),
    md("### 2. Approximate search (index + fresh tail)"),
    code("""
hits = mgr.search(query, k=10)          # nprobe defaults to the tuned value; pass nprobe=... to trade speed for recall
display(hits)
"""),
    md("### 3. Exact search (ground truth, slower)"),
    code("""
display(mgr.search_exact(query, k=10))
"""),
    md("""
### 4. Eventhouse: search directly in KQL
```kusto
let q = dynamic([ ...query embedding... ]);
Docs_VecSearch(q, 10)              // id, score, source
Docs_VecSearchRows(q, 10)          // joined back to the source rows
Docs_VecSearch(q, 10, 32)          // higher nprobe = higher recall, more work
Docs_VecSearchExact(q, 10)         // brute force
```
### 5. Lakehouse: millisecond in-session search
Loads the active index into notebook memory (FAISS IndexIVFFlat on the same centroids if FAISS is installed).
"""),
    code("""
if STORE == "lakehouse":
    mem = store.load_in_memory()
    scores, ids = mem.search(query, k=10)
    print(list(zip(ids[0], scores[0])))
"""),
])

books["04_maintenance_auto_reindex.ipynb"] = nb([
    md("""
# 04 · Maintenance and auto re-index (schedule daily or hourly)
1. Partial index of new rows.
2. Health check on samples: drift (quantisation error ratio), growth, recall vs. exact, list balance, age.
3. Act on the **admin policy**: nothing, raise `nprobe` (cheap fix when only recall dipped),
   full re-index (`POLICY_MODE="auto"`), or log an alert (`"recommend"`).

Every decision is written to the `<table>_VecLog` / `<table>_veclog` table for auditing.
"""), INSTALL, INSTALL_CODE, PARAMS, SETUP,
    code("""
result = mgr.maintain()
import json; print(json.dumps(result["decision"], indent=2))
"""),
    code("""
import pandas as pd
display(pd.DataFrame([result["health"]]).T.rename(columns={0: "value"}))
"""),
    md("Fail the pipeline run on an alert so admins get notified (optional):"),
    code("""
# if result["decision"]["action"] == "alert": raise RuntimeError("Vector index needs attention: " + "; ".join(result["decision"]["reasons"]))
"""),
])

books["05_validation.ipynb"] = nb([
    md("""
# 05 · Validation
**Part A – algorithm checks (no index needed, runs anywhere):** normalisation, recall vs. exact search,
work saved, list balance, e-means vs. Lloyd k-means, and the drift trigger firing on new-topic data only.

**Part B – live checks against your deployed index:** stored vectors are unit length, coverage,
live recall@10 vs. exact search, latency vs. exact, self-retrieval, and a dry run of the re-index policy.
Each check prints PASS/FAIL with its threshold.
"""), INSTALL, INSTALL_CODE, PARAMS,
    md("## Part A · Algorithm checks"),
    code("""
from fabric_search._indexing.validation import synthetic_embeddings, offline_benchmark, drift_simulation, live_validation, as_table
from fabric_search._indexing import IndexConfig

USE_REAL_SAMPLE = False          # True: run Part A on a sample of your own table (needs the SETUP cell below first)
raw = synthetic_embeddings(n=50_000, d=64, topics=200)
bench = offline_benchmark(raw, IndexConfig(metric=METRIC, build_effort=BUILD_EFFORT, search_effort=SEARCH_EFFORT), baselines=("numpy_lloyd",))
display(as_table(bench["checks"]))
"""),
    code("""
new_topics = synthetic_embeddings(n=6_000, d=64, topics=40, seed=99)
display(as_table(drift_simulation(raw, new_topics)))
"""),
    md("## Part B · Live checks"), SETUP,
    code("""
if USE_REAL_SAMPLE:
    _, sample = store.sample_source(50_000)
    display(as_table(offline_benchmark(sample, IndexConfig(metric=METRIC, build_effort=BUILD_EFFORT, search_effort=SEARCH_EFFORT))["checks"]))
checks = live_validation(mgr, n_queries=50, k=10)
report = as_table(checks)
display(report)
assert report["result"].eq("PASS").all(), "validation failed - see FAIL rows"
"""),
])

os.makedirs(OUT, exist_ok=True)
for name, book in books.items():
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(book, f, indent=1)
print("wrote", len(books), "notebooks")
