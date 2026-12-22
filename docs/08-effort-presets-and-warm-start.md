# Effort presets and warm-start re-index

## Effort presets

Two settings work like the effort controls on a vector field in Foundry IQ (Azure AI Search):

| This package | Foundry IQ (HNSW) | Trades |
|---|---|---|
| `build_effort` | `efConstruction` | Build time and compute against cluster quality |
| `search_effort` | `efSearch` | Query latency against recall |
| `search(..., effort=...)` | Raising `efSearch` | The same trade for one query, with no rebuild |

Each level is `fast`, `balanced` (the default) or `accurate`.

### Build effort

| Level | e-means passes (`nepochs`) | Training rows per list (`max_points_per_centroid`) | Passes on a warm re-index (`warm_start_nepochs`) |
|---|---|---|---|
| `fast` | 2 | 64 | 2 |
| `balanced` | 5 | 256 | 3 |
| `accurate` | 8 | 512 | 5 |

* `fast` trains on a quarter of the rows for 40% of the passes: about a tenth of the training maths.
  Use it for large corpora that are re-indexed often, or for a first trial.
* `accurate` costs about 3x `balanced` in training. Use it when recall at a low `nprobe` matters more
  than build cost (it lowers query cost for the life of the index).

### Search effort

| Level | Recall target for nprobe tuning (`target_recall`) | Highest nprobe tuning may pick (`nprobe_max`) | Per-query `effort` |
|---|---|---|---|
| `fast` | 0.90 | 32 | Tuned nprobe x 0.5 |
| `balanced` | 0.95 | 128 | Tuned nprobe x 1 |
| `accurate` | 0.98 | 512 | Tuned nprobe x 2 |

`search_effort` is applied at build time: it sets the recall target that `nprobe` is tuned to and
stored with the index. The per-query `effort` argument scales that stored value for one call.

### Precedence

A preset only fills settings you leave unset. An explicit value always wins:

```python
from fabric_search.indexing import IndexConfig

cfg = IndexConfig(build_effort="fast", search_effort="accurate")
cfg = IndexConfig(build_effort="fast", nepochs=4)      # fast, but 4 passes
print(cfg.effective_settings())                        # what the presets resolved to
```

Per query (Python):

```python
mgr.search(query_vector, k=10, effort="accurate")      # 2x the tuned nprobe
mgr.search(query_vector, k=10, nprobe=16)              # an explicit nprobe wins over effort
```

Per query (Eventhouse KQL): pass the nprobe argument of the search function, for example double the
tuned value shown in the state table: `Docs_VecSearch(q, 10, 32)`.

Every build writes the resolved settings to the log table (`effort` in the `full_index` entry).

## Warm-start re-index

When the index is rebuilt (manually or by the auto re-index policy), training starts from the active
version's centroids instead of random rows, and runs `warm_start_nepochs` passes instead of `nepochs`.

It applies only when all of these hold; otherwise training is cold, as before:

* `warm_start = True` (the default)
* the previous version still exists, with the same `nlist`, dimension and metric
  (a jump to the next power-of-2 `nlist` as the table grows means a cold build)
* the old centroids still fit the data: quantisation error of the new sample under the old centroids
  is at most `warm_start_max_mse_ratio` (default 2.0) times the error at the old build. After a
  wholesale change of corpus or embedding model, a warm start would anchor to stale structure.

Backends: the built-in e-means and FAISS k-means accept starting centroids. The FAISS e-means API
does not, so with `backend="auto"` a warm re-index uses the built-in e-means; with
`backend="faiss_emeans"` set explicitly, re-index trains cold.

### What it saves

A re-index has three costs. Warm start reduces only the first:

1. **Training** on a sample (`max_points_per_centroid x nlist` rows). Warm: 3 passes instead of 5.
2. **Assigning every row** to its nearest centroid. Unchanged: every row must be re-assigned.
3. **Reading and rewriting every row** (Delta write and Z-order, or Kusto ingestion). Unchanged, and
   usually the largest cost in Fabric.

Share of the distance maths saved at the `balanced` defaults (I/O excluded):

| Rows | nlist | Training sample | Training share of maths (cold) | Maths saved by warm start |
|---|---|---|---|---|
| 1M | 1,024 | 262,144 | 57% | 23% |
| 10M | 4,096 | 1,048,576 | 34% | 14% |
| 100M | 8,192 | 2,097,152 | 9% | 4% |

Measured on one CPU (100k x 384 dimensions, 512 lists, synthetic topics):

| Change since last build | Cold, 5 passes | Warm, 3 passes |
|---|---|---|
| 10% of rows on new topics | 7.8 s, error 0.2099 | 5.2 s, error 0.2100 |
| 40% of rows on new topics | 8.3 s, error 0.2249 | 5.6 s, error 0.2094 |

In these tests warm start with 3 passes matched or beat a cold 5-pass build. With 2 passes it was
sometimes up to 10% worse, which is why `balanced` uses 3.

To cut the cost of a re-index further, lower the cost of steps 2 and 3: re-index less often
(raise the thresholds in `ReindexPolicy`), run maintenance at off-peak capacity, or use
`build_effort="fast"`.
