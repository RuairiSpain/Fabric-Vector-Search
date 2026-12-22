# Re-index policy and admin thresholds

An IVF index is only as good as its clusters. As new data arrives, especially new topics, rows
land in clusters that no longer describe them well. Lists grow unevenly, and recall at the same
`nprobe` drops. `04_maintenance_auto_reindex` measures this on samples and acts on the thresholds
below. All of them are fields of `ReindexPolicy` and parameters of the notebook.

## Modes

| `mode` | Behaviour |
|---|---|
| `auto` (default) | A hard breach of any threshold triggers a full re-index (a new version, swapped in atomically). |
| `recommend` | Breaches are written to the log as an `alert` action. Nothing is rebuilt. Use for change-controlled environments. |
| `off` | Health is measured and logged. No decisions are made. |

## Signals and thresholds

| # | Signal | How it is measured | Warn | Re-index (hard) | Raise it when | Lower it when |
|---|---|---|---|---|---|---|
| 1 | **Drift**: `mse_ratio` | Mean squared distance from recent rows to their nearest centroid, divided by the same measure on a held-out sample at build time. For cosine, squared distance = 2 - 2·cos. | 1.10 | **1.20** | Data is naturally noisy and recall stays fine | New topics must be found reliably (support, news, catalogues) |
| 2 | **Growth**: `new_rows_fraction` | Rows added by partial indexing since the build, divided by rows at build | 0.25 | **0.50** | Data is append-only and stationary (logs, telemetry) | The corpus changes fast |
| 3 | **Accuracy**: `recall` | Recall@10 at the active nprobe vs exact search, on a sample of the index plus recent rows, with queries drawn from recent rows | 0.93 | **0.90** | — | Answers must be complete (RAG over policy documents) |
| 4 | **Balance**: `imbalance` | FAISS imbalance factor `k·Σnᵢ² / N²` (1.0 = even). Uneven lists mean uneven latency. | 2.0 | **3.0** | Natural topic sizes are very skewed | Latency must be predictable |
| 4b | `largest_list_ratio` | Biggest list divided by the mean list size | — | **10** | | |
| 5 | **Dead lists**: `dead_list_fraction` | Share of lists with less than 10% of the mean size. Mostly wasted capacity, small accuracy impact. | 0.20 | **0.50** | | |
| 6 | **Age**: `max_index_age_days` | Days since the full build (0 = off) | — | **30** | Data is static | You want a routine monthly refresh |

### Guards
| Field | Default | Purpose |
|---|---|---|
| `min_hours_between_reindex` | 12 | Cooldown. A breach inside the cooldown is logged as `alert` instead of starting another build. |
| `min_new_rows_for_check` | 1,000 | Drift is not judged on a handful of rows. |
| `allow_nprobe_autotune` | true | If **only** recall breaches and drift is fine, first try the cheaper fix: raise `nprobe` until recall is back above `recall_min` (up to `nprobe_max`). The new nprobe is baked into the search function or state. |

## Decision order
1. Measure every signal. Warnings are logged.
2. Low recall with no other breach and drift within limits: **tune nprobe** if that restores recall.
3. Any hard breach: **re-index** (`auto`) or **alert** (`recommend`, or inside the cooldown).
4. Otherwise: **none**.

Each run writes the full health report and the decision to `<src>_VecLog` (Eventhouse) or
`<src>_veclog` (Lakehouse).

## Starting points by workload

| Workload | Suggested changes from the defaults |
|---|---|
| RAG over a slowly changing document library | `recall_min=0.93`, `mse_ratio_max=1.15`, `max_index_age_days=60` |
| Streaming events or telemetry (append-only, stationary) | `new_rows_fraction_max=1.0`, `mse_ratio_max=1.25`, schedule maintenance daily |
| Product catalogue with frequent new categories | `mse_ratio_max=1.10`, `new_rows_fraction_max=0.30`, maintenance every 6 h, cooldown 6 h |
| Regulated or change-controlled | `mode="recommend"`. Alerts are reviewed and 01 is run manually. |

## Why these defaults
* **1.20 drift.** Rebuilding the same data with a different seed typically moves MSE by a few
  percent. A 20% rise means recent rows sit clearly outside the clusters they were assigned to.
  In our synthetic test, same-distribution data measured 1.00 and new-topic data measured above 10.
* **0.50 growth.** By the time half as many rows again have been added, the training sample no
  longer represents the corpus, even without visible drift.
* **0.90 recall.** The build tunes nprobe for 0.95. Falling below 0.90 means a noticeable share of
  true neighbours is missed.
* **3.0 imbalance.** Above this, the largest lists dominate query time. Balanced e-means
  (`IndexConfig.balanced=True`, FAISS 1.16) is the fix if this keeps recurring.

Validate any change with `05_validation`: Part A includes a drift simulation that must trigger on
new-topic data and stay quiet on same-distribution data.
