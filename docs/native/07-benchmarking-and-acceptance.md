# 07 · Benchmarking and acceptance

Nothing here has been measured on Fabric yet. This is how to do it so the numbers can be trusted and compared.

## What to measure

| Measure | Where it comes from |
|---|---|
| Build wall-clock, by phase (sample, train, assign+encode, write, tune) | notebook 01 output + `<table>_veclog` |
| Capacity units consumed | Fabric Capacity Metrics app, filtered to the notebook item and time window |
| Partial index time for N changed rows | notebook 02, `<table>_veclog` |
| Search latency p50 / p95 (Delta index, in memory) | notebook 05 part B, 03 timing cell |
| Recall@10 vs exact | notebook 05 part B (live) and C (codecs) |
| Kernel speed-ups and agreement | notebook 00 / 05 part D, `benchmarks/run_benchmarks.py` |

## Method

1. Same table, same `IndexConfig`, same nlist, same session size for both sides.
2. Baseline: root Spark notebooks (`LakehouseStore`, Z-order layout). Candidate: these Python notebooks.
3. Three runs each; report the median. Discard the first run of the day (cold caches / session start) or report it separately.
4. Sizes: 1 M, 10 M and (if the session allows) 30 M rows at the real dimension.
5. Record runtime versions (`deltalake`, `duckdb`, `pyarrow`, Python), wheel version, vCores, and `cpu_features`.

## Acceptance criteria (proposed)

| Criterion | Target |
|---|---|
| Recall@10 (live, `bfloat16`) | ≥ the Spark store's recall − 0.005 at the same nprobe |
| Full build time, 10 M × 1536 | ≥ 3× faster than the Spark store, or ≥ 3× fewer CU |
| Partial index of 100 k rows | ≤ 50 % of the Spark store's time |
| Delta search p50 (nprobe = tuned) | ≤ the Spark store's p50 |
| In-memory search p50 | ≤ 20 ms per query at 10 M rows, int8 |
| Rust vs NumPy | identical codes (bf16 / f16 / int8 / binary bit-exact), assignments agree on ≥ 99.9 % of rows |
| Stability | 7 days of scheduled partial + maintenance runs without failure |

If a criterion fails, record why (I/O bound? throttling? memory?) before tuning `batch_rows`, `sort_buckets`, or session size.

## Regression guard

CI records kernel benchmarks on every wheel build (artifact `benchmarks-py*`). Add a nightly job that compares
against the last release and fails on > 20 % slowdown (doc 04).
## Codec benchmark sampling

The codec benchmark holds query rows out of the indexed and calibration corpus. It clamps
`k` to the remaining corpus size and oversampling to the number of available candidates.
