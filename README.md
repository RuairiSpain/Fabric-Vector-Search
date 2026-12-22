# fabric_vecindex: e-means vector index for Microsoft Fabric Eventhouse and Lakehouse

A **drop-in approximate nearest-neighbour (ANN) index** for embeddings you already store in a
Fabric **Eventhouse** (KQL database) or **Lakehouse** (Delta tables). It is built for
**semantic similarity search with cosine similarity**.

> Status: solution accelerator, version 0.2.0 (pre-release). It is not a built-in Fabric feature.
> Run `notebooks/05_validation.ipynb` on your own data before relying on it in production.

## Why

| Engine | What you get by default | What this adds |
|---|---|---|
| Eventhouse | Vector16 storage; `series_cosine_similarity` scores **every row** on every query | An IVF index: each query scores only the rows in the `nprobe` nearest clusters |
| Lakehouse | `array<float>` columns, **no vector index** | The same index as sidecar Delta tables, plus a millisecond in-memory search mode |

The clusters are trained with **e-means** (Meta FAIR, Nov 2026; shipped in FAISS 1.16). It is a
mini-batch, exponential-moving-average replacement for k-means. The authors report Lloyd-quality
clusters in roughly a tenth of the passes, which makes **frequent rebuilds cheap**. That is what
lets this accelerator re-index automatically when the data drifts.

## What's in the box

```
src/fabric_vecindex/        Python package (also shipped as a wheel in dist/)
  config.py                 IndexConfig (build/search) and ReindexPolicy (admin thresholds)
  vectors.py                validation and L2 normalisation for cosine
  trainer.py                e-means: FAISS NumpyEmeans if installed, built-in NumPy e-means otherwise
  ivf.py                    reference IVF search, recall@k, nprobe auto-tuning
  health.py                 drift, growth, recall, balance and age metrics, and the re-index decision
  manager.py                VectorIndexManager: full_index / incremental_index / maintain / search
  validation.py             offline and live validation suites
  kql.py                    Eventhouse objects and search functions (rendered KQL)
  stores/eventhouse.py      Eventhouse adapter (Kusto Spark connector + azure-kusto-data)
  stores/lakehouse.py       Lakehouse adapter (Delta, MERGE, Change Data Feed, Z-order)
notebooks/                  01 full index, 02 partial index, 03 search, 04 maintenance, 05 validation
kql/                        rendered Eventhouse objects and search examples for review
docs/                       plan, decision guide, architecture, quickstarts, thresholds, validation, operations
tests/                      unit tests (python -m unittest discover tests)
```

## Five-minute start

1. Upload `dist/fabric_vecindex-0.2.0-py3-none-any.whl` to a Fabric **Environment**, together
   with `faiss-cpu>=1.16` (optional but faster) and `azure-kusto-data` (Eventhouse only). Then
   attach the Environment to the notebooks.
   For production, take the wheel from a GitHub release instead of `dist/`: release wheels
   come with `SHA256SUMS` and a build provenance attestation, which you can check with
   `gh attestation verify fabric_vecindex-0.2.0-py3-none-any.whl --repo <owner>/<repo>`.
2. Import the five notebooks into your workspace and set the parameters cell: `STORE`,
   `SOURCE_TABLE`, `ID_COLUMN`, `VECTOR_COLUMN`, and the Eventhouse URI and database if you use one.
3. Run **01_full_index**, then **05_validation**. Every check should show PASS.
4. Schedule **02_incremental_index** (for example every 15 minutes) and
   **04_maintenance_auto_reindex** (for example daily).
5. Search from a notebook (`mgr.search(vec, k=10)`) or, in an Eventhouse, directly in KQL with
   `Docs_VecSearch(q, 10)`.

Your source table is **never altered**. Everything lives in sidecar objects named after it, and
`Drop` removes them cleanly.

## Read next

* [docs/01-when-to-use.md](docs/01-when-to-use.md): when to use this, and when to use Fabric defaults, DiskANN or Azure AI Search instead
* [docs/02-architecture.md](docs/02-architecture.md): how indexing, partial indexing, versioning and search work
* [docs/03-quickstart-eventhouse.md](docs/03-quickstart-eventhouse.md) and [docs/04-quickstart-lakehouse.md](docs/04-quickstart-lakehouse.md)
* [docs/05-reindex-policy-and-thresholds.md](docs/05-reindex-policy-and-thresholds.md): admin thresholds for automatic re-indexing
* [docs/06-validation.md](docs/06-validation.md) and [docs/07-operations-security-cost.md](docs/07-operations-security-cost.md)
* [docs/09-rust-native-lakehouse-plan.md](docs/09-rust-native-lakehouse-plan.md): plan for a Rust native Lakehouse engine with bfloat16 / int8 / binary vectors and Matryoshka truncation
* [experiments/search-preview](experiments/search-preview/README.md): **alpha** Python search SDK and notebook client. The supported default covers simple text, raw vectors, hybrid search, checked filters and paging where the backend supports them. For implemented experimental workflows, set `export FABRIC_VECSEARCH_ENABLE_PREVIEW=1` before client or reference-server creation. To revert, `unset FABRIC_VECSEARCH_ENABLE_PREVIEW` and recreate the client or restart the app. This never relaxes authorization or backend safety restrictions. See the [SDK feature matrix](experiments/search-preview/docs/12-sdk-feature-matrix.md).
* [experiments/performance](experiments/performance/README.md): **experimental** Rust kernels + Spark-free Lakehouse store (delta-rs, DuckDB), compressed vectors, Python notebooks and GitHub CI/CD
* [docs/08-effort-presets-and-warm-start.md](docs/08-effort-presets-and-warm-start.md): `build_effort` / `search_effort` presets (like AI Search efConstruction / efSearch) and warm-start re-index
* [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md): the plan to take this to general availability

## Licence and attribution
MIT. e-means: Bessa et al., *e-means: outperforming k-means (in one-tenth the epochs)*,
arXiv:2611.09501, 2026; code in `facebookresearch/faiss`, `contrib/e_means` (MIT).
