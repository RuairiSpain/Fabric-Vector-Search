# Validation

`notebooks/05_validation.ipynb` prints a PASS/FAIL table. Run it after every full index, after any
config change, and as part of release testing.

## Part A: algorithm checks (no index needed)
Runs on synthetic topic-clustered embeddings with **random vector lengths** (so normalisation
matters), or on a sample of your own table (`USE_REAL_SAMPLE = True`).

| Check | Pass condition |
|---|---|
| Normalisation: all norms equal 1 | max abs(norm - 1) < 1e-4 |
| Normalisation: dot top-10 equals cosine top-10 | Identical for every probe query. Proves that normalised dot product reproduces cosine ranking. |
| Recall@10 at the auto-tuned nprobe | >= `target_recall` (0.95) |
| Fraction of rows scanned at that nprobe | <= 25% (typically under 5%) |
| List balance (imbalance factor) | <= 3.0 |
| e-means MSE / Lloyd k-means MSE | <= 1.05. Training time for both is reported. |
| Drift simulation: same distribution | Policy decides `none` |
| Drift simulation: new topics | Policy decides `reindex` |

## Part B: live checks on your deployed index

| Check | Pass condition |
|---|---|
| Active index exists | A state row with status `active` |
| Stored vectors unit length (cosine) | Within 2e-2. Eventhouse Vector16 stores bfloat16, about 3 significant digits. |
| Coverage | Indexed rows / source rows >= 0.98. The rest is in the exact tail. |
| Imbalance factor | <= policy `imbalance_max` |
| Live recall@10 vs exact | >= policy `recall_min`, over 50 queries sampled from the source |
| Median latency: index vs exact | Index is not slower. The speed-up factor is reported. |
| A stored vector finds itself | >= 90% of 10 probes |
| Re-index policy (dry run) | `none` on a freshly built index |

On Spark, validate the supported `array<float>` and `array<double>` source schemas separately.
For each, build the float sidecar, then exercise both an upsert and a delete-only CDF batch before
incremental indexing. Search must include current tail vectors and exclude deleted IDs even when
the tail contains no vectors. Repeat after advancing the watermark. Integer, decimal and string
arrays are not part of this compatibility check.

## Reference results (synthetic, CPU, this repository's tests)
40,000 x 64-dimension vectors from 200 topics, `nlist=256`, built-in e-means with 5 passes:
* recall@10 = 0.996 at nprobe = 1, scanning about 0.5% of rows; 1.000 at nprobe = 2
* e-means trained 4 to 7 times faster than NumPy Lloyd k-means with 25 iterations, with lower error. Two machines:
  2 s vs 8 s, and 0.35 s vs 2.4 s (12-core Arm laptop, December 2026)
* drift simulation: `mse_ratio` 1.01 on same-distribution data (no action), 11.6 on new topics (re-index)

These are illustrative. Real embeddings are less clustered, so expect a higher nprobe (typically
8-32 lists at 1536 dimensions). Always validate on your own data.

## Unit tests
`python -m pytest -q tests` runs the tests of the whole package. For the vector index they cover normalisation,
training, IVF recall, the policy decisions (drift, growth, age, cooldown, recommend mode, nprobe-first) and the KQL
generation. `AGENTS.md` lists the packages to install first and the other checks.
Offline recall benchmarks split query rows from the training and indexed corpus, and use the
remaining corpus size as the upper bound for `k`. Probe sweeps include the configured cap even
when it is not a power of two.
