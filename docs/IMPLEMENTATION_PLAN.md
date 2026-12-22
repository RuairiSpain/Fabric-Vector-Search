# Implementation plan: e-means vector indexing for Fabric (drop-in, path to GA)

> **Update for 1.0.0b1.** This plan covers the vector index only and was written first. Hybrid keyword search, filters,
> compressed vectors and permission trimming, listed below as out of scope or for v2, are now in the package: see the
> [feature matrix](search/12-feature-matrix.md). Phase 1, tests on live Fabric items, is still open and comes before a
> stable release.

## 1. Goal
Give Fabric customers who keep embeddings in an **Eventhouse** or a **Lakehouse** a drop-in,
self-maintaining approximate vector index for **cosine semantic similarity search**. It should be
much less work per query than brute force, always fresh, and simple to validate, without moving
data to another service.

## 2. Scope

| In scope (v1) | Out of scope (v1) |
|---|---|
| Eventhouse and Lakehouse (Delta) sources, unchanged | SQL database in Fabric (DiskANN already exists there), Warehouse |
| Cosine (default, normalised) and Euclidean metrics | Maximum inner product on un-normalised vectors, hybrid keyword search |
| Full index, partial (incremental) index, auto re-index with admin thresholds | Multi-vector or late-interaction (ColBERT-style) retrieval |
| Notebook, KQL function and Python API search | A hosted REST endpoint (customers can wrap the KQL function or a notebook) |
| Validation notebook and unit tests | Product-quantised (compressed) storage (planned for v2: IVF-PQ / int8) |

## 3. Requirements traceability

| Requirement | Where it is met |
|---|---|
| Drop-in for an existing Eventhouse or Lakehouse | Sidecar objects only; the source table is never altered (`stores/`, `kql.py`) |
| Use e-means for indexing | `trainer.py`: FAISS `NumpyEmeans` (spherical for cosine), with a built-in NumPy e-means fallback |
| Cosine means normalised data | `vectors.py` and `config.IndexConfig.normalize`: corpus, queries and centroids are unit vectors. KQL uses scale-invariant `series_cosine_similarity`. Proven in validation Part A and B. |
| Full index option | `VectorIndexManager.full_index()`, notebook 01 |
| Partial index for newly ingested data | `incremental_index()`, notebook 02; Eventhouse ingest-time update policy; Lakehouse Change Data Feed MERGE (including deletes) |
| Auto re-index when the index is no longer accurate, with admin thresholds | `health.py`, `ReindexPolicy`, notebook 04, docs/05 |
| Validation notebook | Notebook 05 + `validation.py` (offline + live, PASS/FAIL) |
| Documentation and how-to guide | README, docs/01-07, `kql/` scripts |
| When to use it over Fabric defaults and other indexes | docs/01-when-to-use.md |

## 4. Architecture decisions

| # | Decision | Rationale | Alternative rejected |
|---|---|---|---|
| AD1 | **IVF** with e-means centroids | IVF maps onto tables (a `cluster_id` column filter), so it works in KQL and Spark without a custom engine | Graph indexes (HNSW/DiskANN) need random access across many rows and can't be expressed as table filters |
| AD2 | **Sidecar tables per version**, with an atomic swap | Zero change to customer tables; instant rollback; no read-only windows | In-place `cluster_id` column on the source (intrusive; Eventhouse rows are immutable) |
| AD3 | **Exact tail** for rows newer than the watermark | Freshness without rebuilds; ingestion is never blocked | Making new rows wait for the next partial index |
| AD4 | **Spherical e-means on unit vectors** for cosine | Clustering and search optimise the same similarity | Euclidean clustering on raw vectors (routes by length, not meaning) |
| AD5 | **Policy-driven re-index** measured on samples | Cheap to run daily; explainable decisions with an audit log | Fixed-interval rebuilds (wasteful or too late) |
| AD6 | **FAISS when present, built-in fallback** | Works on any Fabric runtime on day one; faster with FAISS 1.16 | A hard dependency on FAISS (fails where the wheel is blocked) |

## 5. Delivery phases

### Phase 0: Foundation (done: this package, v0.1.0)
* Core library, both store adapters, five notebooks, KQL templates, docs and unit tests.
* Offline validation on synthetic data: recall 0.997 @10 scanning about 0.5% of rows; drift trigger verified.
* **Not yet verified:** execution against live Fabric Eventhouse and Lakehouse. That is Phase 1.

### Phase 1: Hardening on live Fabric (about 4 weeks)
| Workstream | Tasks | Exit criteria |
|---|---|---|
| Live integration | Run 01-05 on Fabric runtime 1.3+ against (a) the Eventhouse Wikipedia tutorial table and (b) a 1M+ row Lakehouse table. Fix connector type mappings (dynamic as JSON text, array<float>), datetime literals, permissions. | All notebooks green on both stores; validation PASS |
| Scale benchmarks | 1M / 10M / 100M rows x 768 / 1536 / 3072 dimensions. Measure build time, CU, storage, p50/p95 latency, recall@10 vs nprobe. Compare with brute force (Eventhouse), DiskANN (SQL database in Fabric) and Azure AI Search. | Published benchmark report with reproducible scripts |
| Correctness | Property tests (normalisation, versions, watermark ranges, delete propagation); chaos tests (kill a build mid-way, concurrent partial index and rebuild) | No lost or duplicated rows; rollback works |
| Ingest mode | Measure update-policy cost vs nlist and batch size; document limits | A sizing table in docs/03 |

### Phase 2: Public beta (about 6 weeks)
| Workstream | Tasks |
|---|---|
| Packaging | Publish the wheel (PyPI + GitHub releases); Fabric Environment YAML; a Data pipeline template (02 + 04 + 05); `fabric-cicd` / Git-integration friendly layout |
| Usability | `mgr.status()` summary; clearer errors (missing CDF, wrong vector type, permissions); a Lakehouse SQL-endpoint view for indexed tables |
| Performance | Optional GPU e-means (Torch backend) for >100M rows; FAISS `index.cp.use_emeans` IVF path for in-memory mode; balanced e-means option exposed and benchmarked |
| v2 candidates | IVF-PQ / int8 storage for lower memory; filtered search (pre-filter by tenant/category + IVF); multiple vector columns per table |
| Feedback | 5-10 design-partner customers; telemetry: opt-in, aggregated only (rows, nlist, nprobe, recall, timings), never vectors or ids |

### Phase 3: General availability (about 6 weeks)
**GA exit criteria**
1. Recall: live recall@10 >= 0.95 at the tuned nprobe on at least 3 real embedding datasets (768-3072 dimensions).
2. Performance: at 10M rows, at least 10x fewer rows scored per query than brute force, with p95 latency reported per store and published.
3. Freshness: new rows searchable at the next query (tail); a partial index keeps the tail below 1% of rows at the recommended schedule.
4. Reliability: build and partial-index failures leave the previous version serving; rollback documented and tested.
5. Security review passed: identity flow, no secrets stored, RLS guidance, data stays in tenant, dependency scan (FAISS, azure-kusto-data).
6. Docs complete: decision guide, quickstarts, thresholds, troubleshooting, upgrade and versioning policy (semver; state schema migrations).
7. Support model agreed: issue triage SLA, owner team, release cadence.

## 6. Roles

| Role | Responsibility |
|---|---|
| Product owner | Scope, design partners, GA decision |
| Tech lead (vector search) | Architecture, e-means and IVF correctness, benchmarks |
| Fabric engineer (Eventhouse/KQL) | KQL objects, update policy, connector, permissions |
| Fabric engineer (Spark/Delta) | Lakehouse adapter, CDF, layout, in-memory mode |
| QA / perf | Test matrix, scale and chaos tests, validation sign-off |
| Docs / CSA field | Guides, samples, customer enablement |

## 7. Test matrix (Phase 1-3)

| Dimension | Values |
|---|---|
| Store | Eventhouse (scheduled / ingest mode); Lakehouse (cdf / column / antijoin) |
| Rows | 50k, 1M, 10M, 100M |
| Dimensions | 384, 768, 1536, 3072 |
| Metric | cosine (normalised), euclidean |
| Backend | faiss_emeans, builtin_emeans (baselines: faiss_kmeans, numpy_lloyd) |
| Change pattern | Append-only, updates, deletes, new-topic drift, skewed topics |
| Failure | Build killed mid-way, partial index failure, concurrent runs, token expiry |

## 8. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| e-means is new (Nov 2026) and its API may change | Break on FAISS upgrade | Pin `faiss-cpu` versions; built-in fallback; contract tests against FAISS releases |
| Kusto Spark connector type mapping (dynamic <-> array) | Write or read failures | JSON text round-trip implemented; covered in Phase 1 integration tests |
| Large tail if partial indexing stalls | Query latency rises | Tail-size metric in the log; alert; ingest mode |
| Ingest-mode cost at large nlist | CU spikes during ingestion | Documented limit (nlist <= 4096); default is scheduled mode |
| Selective filters reduce IVF effectiveness | Low recall for filtered queries | Guidance: filter then exact search; v2 filtered IVF |
| RLS not inherited by sidecar tables | Data exposure | Docs guidance; grant via `<src>_VecSearchRows` only; Phase 3 security review |
| Customers expect a native Fabric feature | Support confusion | Clear "solution accelerator" positioning; feedback channel to the Fabric product group |

## 9. Open questions
1. Distribution channel: open-source repo (GitHub + PyPI), Fabric workload (Workload Development Kit), or proposal for a native Eventhouse feature?
2. Ownership and support model after GA.
3. Should v1 include filtered search (tenant or category pre-filter), or defer it to v2?
4. Benchmark datasets that can be published (licence-clean embeddings).
