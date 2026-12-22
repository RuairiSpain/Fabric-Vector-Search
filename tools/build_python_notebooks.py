"""Generates the Fabric *Python* notebooks in ../notebooks (nbformat 4 JSON, importable into Fabric).

They do the same jobs as the root notebooks (01-05) but run in a Python notebook (no Spark) with
DeltaLakehouseStore (delta-rs + DuckDB + Rust kernels). 00 is new: install + environment check.
Re-run after editing:  python tools/build_notebooks.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks", "python")
CELL_META = {"microsoft": {"language": "python", "language_group": "jupyter_python"}}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s, tags=None):
    meta = json.loads(json.dumps(CELL_META))
    if tags:
        meta["tags"] = tags
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def nb(cells):
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernel_info": {"name": "jupyter", "jupyter_kernel_name": "python3.11"},
                         "kernelspec": {"name": "jupyter", "display_name": "Jupyter"},
                         "language_info": {"name": "python"},
                         "microsoft": {"language": "python", "language_group": "jupyter_python"}}}


SIZE = md("""
### Session size (optional)
Python notebooks start with 2 vCores / 16 GB. The Rust kernels use every core, so large builds finish
faster on a bigger session: uncomment the next cell **as the first cell you run** (it restarts the session).
""")
SIZE_CODE = code("""
# %%configure -f
# {"vCores": 8}
""")

INSTALL = md("""
### Install
Upload the two wheels from the GitHub release (or the CI artifact) to the default lakehouse folder
`Files/wheels/`, then run the cell. Python notebooks cannot use Fabric Environments, so the install is
per session (a few seconds). deltalake, duckdb, polars and pyarrow are already in the runtime and are
**not** reinstalled.
""")
INSTALL_CODE = code("""
import glob
WHEEL_DIR = "/lakehouse/default/Files/wheels"          # attach a default lakehouse to this notebook
wheels = sorted(glob.glob(f"{WHEEL_DIR}/fabric_vecindex-*.whl")) + sorted(glob.glob(f"{WHEEL_DIR}/fvx_perf-*.whl"))
assert wheels, f"no wheels in {WHEEL_DIR}"
%pip install --quiet --no-deps {" ".join(wheels)}
""")

PARAMS = code('''
# ---------------- parameters (tagged "parameters" for pipeline runs) ----------------
WORKSPACE_ID = "<workspace-guid>"        # Settings > About, or notebookutils.runtime.context
LAKEHOUSE_ID = "<lakehouse-guid>"        # lakehouse that holds the source table
SCHEMA = None                            # "dbo" (or your schema) for schema-enabled lakehouses
SOURCE_TABLE = "docs"                    # existing Delta table with your embeddings (never modified)
ID_COLUMN = "id"
VECTOR_COLUMN = "embedding"              # array<float> or array<double>
METRIC = "cosine"                        # "cosine" for semantic similarity (vectors are L2-normalised)
BUILD_EFFORT = "balanced"                # fast | balanced | accurate   (like AI Search efConstruction)
SEARCH_EFFORT = "balanced"               # fast | balanced | accurate   (like AI Search efSearch)
WARM_START = True
CHANGE_MODE = "cdf"                      # cdf | column | antijoin
CHANGE_COLUMN = None                     # e.g. "modified_at" when CHANGE_MODE = "column"
# Required for writes: set to your deployment's exclusion context factory (see doc 05).
WRITER_COORDINATOR = None                # None: read-only; do not use a no-op or TTL-only lease

# Storage / compression (docs/06-codecs-and-truncation.md)
VECTOR_CODEC = "bfloat16"                # float32 | bfloat16 | float16 | int8 | binary
KEEP_ORIGINAL = None                     # None = codec default (int8/binary keep a bfloat16 copy for rescoring)
OVERSAMPLING = None                      # None = codec default (int8: 4, binary: 10)
TRUNCATE_DIMENSION = None                # MRL models only (e.g. text-embedding-3-*): 256 / 512 / 1024
THREADS = None                           # None = all vCores

# Re-index policy (admin thresholds) - root docs/05-reindex-policy-and-thresholds.md
POLICY_MODE = "auto"
MSE_RATIO_MAX = 1.20
NEW_ROWS_FRACTION_MAX = 0.50
RECALL_MIN = 0.90
IMBALANCE_MAX = 3.0
MAX_INDEX_AGE_DAYS = 30
MIN_HOURS_BETWEEN_REINDEX = 12
''', tags=["parameters"])

SETUP = code('''
import fabric_search._native as native
from fabric_search._native import DeltaLakehouseStore, PerfConfig, tables_uri
from fabric_search._indexing import IndexConfig, ReindexPolicy
from fabric_search._indexing.manager import VectorIndexManager

print(native.backend_info())                       # backend 'rust' expected; 'numpy' = wheel without native module
native.accelerate()                                # Rust kernels inside training / tuning / health checks
perf = PerfConfig(vector_codec=VECTOR_CODEC, keep_original=KEEP_ORIGINAL, oversampling=OVERSAMPLING,
                  truncate_dimension=TRUNCATE_DIMENSION, threads=THREADS)
store = DeltaLakehouseStore(tables_uri(WORKSPACE_ID, LAKEHOUSE_ID, SCHEMA), SOURCE_TABLE, ID_COLUMN, VECTOR_COLUMN,
                           metric=METRIC, change_mode=CHANGE_MODE, change_column=CHANGE_COLUMN, perf=perf,
                           writer_coordinator=WRITER_COORDINATOR)
cfg = IndexConfig(metric=METRIC, build_effort=BUILD_EFFORT, search_effort=SEARCH_EFFORT, warm_start=WARM_START)
policy = ReindexPolicy(mode=POLICY_MODE, mse_ratio_max=MSE_RATIO_MAX, new_rows_fraction_max=NEW_ROWS_FRACTION_MAX,
                       recall_min=RECALL_MIN, imbalance_max=IMBALANCE_MAX, max_index_age_days=MAX_INDEX_AGE_DAYS,
                       min_hours_between_reindex=MIN_HOURS_BETWEEN_REINDEX)
mgr = VectorIndexManager(store, cfg, policy)
''')

HEAD = [SIZE, SIZE_CODE, INSTALL, INSTALL_CODE, PARAMS]
books = {}

books["00_setup_and_check.ipynb"] = nb([
    md("""
# 00 · Setup and environment check (Python notebook, no Spark)
Run once per workspace, and after every runtime or wheel upgrade.
1. Installs the wheels and shows which kernels run (**rust** or the NumPy fallback), the CPU features and threads.
2. **Preflight** on the source table: readable by delta-rs, vector dimension, Change Data Feed enabled,
   deletion vectors (delta-rs reads tables with them only if your runtime's delta-rs supports it; the index
   tables are always created without them).
3. A 20-second kernel benchmark on this machine (Rust vs NumPy).
"""), *HEAD, SETUP,
    code("""
import json, pandas as pd
rep = store.preflight()
print(json.dumps({k: v for k, v in rep.items() if k not in ("properties",)}, indent=2, default=str))
for w in rep.get("warnings", []):
    print("WARNING:", w)
assert rep["ok"], "fix the source table before building"
"""),
    code("""
from fabric_search._native.bench import kernel_benchmark
display(kernel_benchmark(n=100_000, d=rep["dimension"] or 384, nlist=512, repeats=2))
"""),
    md("""
**Enable Change Data Feed** (recommended, needed for `CHANGE_MODE="cdf"`; run once in a Spark notebook or SQL):
```sql
ALTER TABLE docs SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
```
"""),
])

books["01_full_index.ipynb"] = nb([
    md("""
# 01 · Full index (Python notebook, delta-rs + Rust)
Same job as the root `01_full_index` notebook without a Spark session:
1. Freeze a watermark (source Delta version for CDF).
2. Sample with DuckDB, **L2-normalise for cosine**, (optionally truncate), train e-means centroids (warm start when possible).
3. Stream the source in Arrow batches: assign (Rust, fused), encode with `VECTOR_CODEC`, route rows into cluster ranges.
4. Write the index **sorted by cluster_id in one Delta commit** (no OPTIMIZE / Z-ORDER pass).
5. Tune `nprobe`, activate atomically, keep the previous version for rollback.
"""), *HEAD, SETUP,
    code("""
state = mgr.full_index(reason="initial build")
print(state.to_json())
print("layout:", state.extra.get("layout"), " kernels:", state.extra.get("kernels"))
"""),
    code("""
import pandas as pd
display(pd.DataFrame(state.extra.get("nprobe_curve", [])))
"""),
])

books["02_incremental_index.ipynb"] = nb([
    md("""
# 02 · Partial (incremental) index
Indexes only rows changed since the watermark with the active centroids (no retraining). Schedule every
5-60 minutes. Rows not yet indexed are still found by search (exact "unindexed" tail).
`CHANGE_MODE="cdf"`: inserts, updates and deletes (latest change per id wins) are applied with delta-rs MERGE / DELETE.
After many runs, `store.compact()` merges small files (optionally `zorder=True`).
"""), *HEAD, SETUP,
    code("""
rows = mgr.incremental_index()
print(f"indexed {rows:,} new/changed rows")
"""),
    code("""
# optional, e.g. once a day: merge the small files partial runs create
# print(store.compact())
"""),
])

books["03_search.ipynb"] = nb([
    md("""
# 03 · Search
Cosine queries are L2-normalised (and truncated when `TRUNCATE_DIMENSION` is set) automatically.
With `int8` / `binary`, the codes find `k x OVERSAMPLING` candidates and the kept full-precision copy re-ranks them.
"""), *HEAD, SETUP,
    code("""
ids, vecs = store.sample_source(1)       # demo: reuse a stored vector; use your embedding model's output in practice
query = vecs[0]
"""),
    md("### Approximate search on the Delta index (index + fresh tail)"),
    code("""
display(mgr.search(query, k=10))                    # effort="fast" | "balanced" | "accurate" per call, or nprobe=...
"""),
    md("### Exact search (ground truth over the original full-dimension vectors; slow)"),
    code("""
display(mgr.search_exact(query, k=10))
"""),
    md("""
### In-memory search (milliseconds per query)
Loads the active index into notebook RAM in its **compressed** form (`int8`: 1 byte per dimension) and scans
probed lists with the Rust kernels. Memory = rows x bytes per vector (+ rescore copy).
"""),
    code("""
mem = store.load_in_memory()
print(f"{mem.memory_bytes/1e6:,.1f} MB in memory")
scores, hit_ids = mem.search(query, k=10)
list(zip(hit_ids[0], scores[0]))
"""),
    code("""
import time
t = time.perf_counter(); _ = mem.search(vecs, k=10); print(f"{(time.perf_counter()-t)*1000:.1f} ms")
"""),
])

books["04_maintenance_auto_reindex.ipynb"] = nb([
    md("""
# 04 · Maintenance and auto re-index (schedule hourly or daily)
Partial index -> health check (drift, growth, recall, balance, age) -> act on the admin policy:
nothing, raise nprobe, full re-index (warm start when the old centroids still fit) or alert.
Decisions are logged to `<table>_veclog`.
"""), *HEAD, SETUP,
    code("""
result = mgr.maintain()
import json; print(json.dumps(result["decision"], indent=2))
"""),
    code("""
import pandas as pd
display(pd.DataFrame([result["health"]]).T.rename(columns={0: "value"}))
"""),
    code("""
# if result["decision"]["action"] == "alert": raise RuntimeError("Vector index needs attention: " + "; ".join(result["decision"]["reasons"]))
"""),
])

books["05_validation.ipynb"] = nb([
    md("""
# 05 · Validation
**A - algorithm checks** (synthetic, runs anywhere) - same as the root notebook.
**B - live checks** against the deployed index: unit length, coverage, live recall@10 vs exact, latency, self-retrieval, policy dry run.
**C - codec / truncation check on YOUR embeddings**: recall@10 and bytes per vector for each codec, with and without rescoring.
Pick the smallest codec whose recall meets your target before changing `VECTOR_CODEC`.
**D - Rust vs NumPy**: speed and numerical agreement on this machine.
"""), *HEAD,
    md("## A · Algorithm checks"),
    code("""
import fabric_search._native as native; native.accelerate()
from fabric_search._indexing.validation import synthetic_embeddings, offline_benchmark, drift_simulation, live_validation, as_table
from fabric_search._indexing import IndexConfig
raw = synthetic_embeddings(n=50_000, d=64, topics=200)
bench = offline_benchmark(raw, IndexConfig(metric=METRIC, build_effort=BUILD_EFFORT, search_effort=SEARCH_EFFORT), baselines=("numpy_lloyd",))
display(as_table(bench["checks"]))
display(as_table(drift_simulation(raw, synthetic_embeddings(n=6_000, d=64, topics=40, seed=99))))
"""),
    md("## B · Live checks"), SETUP,
    code("""
checks = live_validation(mgr, n_queries=50, k=10)
report = as_table(checks)
display(report)
"""),
    md("## C · Codecs and truncation on your data"),
    code("""
from fabric_search._native.bench import codec_benchmark
_, sample = store.sample_source(30_000)
truncs = [None] + [t for t in (256, 512, 1024) if t < sample.shape[1]]      # only meaningful for MRL models
codec_report = codec_benchmark(sample, n_queries=200, k=10, truncations=truncs)
display(codec_report)
"""),
    md("## D · Rust vs NumPy on this machine"),
    code("""
from fabric_search._native.bench import kernel_benchmark
display(kernel_benchmark(n=200_000, d=sample.shape[1], nlist=1024, repeats=2))
"""),
    code("""
assert report["result"].eq("PASS").all(), "live validation failed - see FAIL rows"
"""),
])

os.makedirs(OUT, exist_ok=True)
for name, book in books.items():
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(book, f, indent=1)
print("wrote", len(books), "notebooks")
