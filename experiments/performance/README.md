# experiments/performance — Rust kernels and a Spark-free Lakehouse store

> **Status: experimental.** The Python layer is tested (25 unit/integration tests on the NumPy path).
> The Rust crates are written to match the NumPy reference kernel for kernel, but were **not compiled in the
> authoring environment** (no Rust toolchain there). The GitHub workflow compiles them, runs the Rust unit
> tests and checks Rust == NumPy on every pull request. Treat the first green CI run as the real gate.

This folder adds a faster way to build and search the e-means IVF index in a **Fabric Lakehouse**, as a
drop-in next to the root package (`fabric_vecindex`). Nothing in the root package changes.

| | Root package (Spark) | This experiment |
|---|---|---|
| Notebook type | PySpark | **Python** (single node, 2–64 vCores, no Spark start-up) |
| Read / write Delta | Spark | **DuckDB** reads, **delta-rs** writes / MERGE / DELETE / CDF (both preinstalled in Fabric) |
| Math | NumPy | **Rust** (`fvx_perf._native`, PyO3) with NumPy fallback |
| Index layout | write, then `OPTIMIZE ZORDER BY cluster_id` | written **sorted by cluster_id in one commit** (no second pass) |
| Stored vectors | float32 | float32, **bfloat16 (default)**, float16, **int8**, **binary**, + optional rescoring copy |
| Truncation (MRL models) | no | `truncate_dimension` |
| Index manager, policy, presets, warm start | `VectorIndexManager` | **same** `VectorIndexManager` (store is plug-compatible) |
| Eventhouse | yes | no store (no gain: search runs in KQL); `fvx_perf.accelerate()` still speeds up training |

## What is in the folder

```
experiments/performance/
├── Cargo.toml, rust-toolchain.toml, deny.toml   Rust workspace (toolchain pinned to 1.83.0)
├── crates/fvx-core/        pure Rust kernels: normalise, truncate, fused assign, cluster sums, codecs, scoring
├── crates/fvx-py/          PyO3 bindings -> Python module fvx_perf._native
├── python/fvx_perf/        Python package: kernels (Rust or NumPy), codecs, FastLakehouseStore, MemoryIVF, benchmarks
├── tests/                  unit + store tests (MemoryIO), local delta-rs integration test, Rust/NumPy parity tests
├── benchmarks/             run_benchmarks.py (kernel speed, codec recall)
├── notebooks/              Fabric Python notebooks 00-05 (same jobs as the root notebooks 01-05)
├── tools/build_notebooks.py  regenerates the notebooks
├── docs/                   architecture, developer setup, build, CI/CD, Fabric guide, codecs, benchmarks, risks
└── pyproject.toml          maturin build: one abi3 wheel for CPython >= 3.10 (manylinux_2_28 x86_64)
```
The CI/CD workflow is at the repository root in `.github/workflows/perf-native.yml` (GitHub only runs workflows
from there); its path filters keep it scoped to this folder.

## Quick start — developer (step by step)

Full detail: [docs/02-developer-setup.md](docs/02-developer-setup.md) and [docs/03-build-test-and-package.md](docs/03-build-test-and-package.md).

1. **Install the tools** (once):
   * Rust via [rustup](https://rustup.rs) — the pinned toolchain (1.83.0 + rustfmt + clippy) installs itself on first `cargo` use in this folder.
   * Python 3.10–3.12 and a virtual environment.
   * A C toolchain/linker: Linux `build-essential`; macOS `xcode-select --install`; Windows "Desktop development with C++" (Visual Studio Build Tools). Fabric wheels are built on Linux (CI or Docker).
2. **Create the environment** (from the repository root):
   ```bash
   python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -e .                                          # root package fabric_vecindex
   pip install -e "experiments/performance[dev]"             # builds the Rust module (maturin) + test deps
   ```
3. **Check the Rust side**:
   ```bash
   cd experiments/performance
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test -p fvx-core --release
   cargo run --release -p fvx-core --example kernels -- 200000 384 1024
   ```
4. **Rebuild after Rust changes** (fast inner loop): `maturin develop --release`
5. **Run the Python tests**: `python -m pytest -q tests` (parity tests run because the native module is now installed;
   `FVX_FORCE_NUMPY=1` forces the fallback).
6. **Benchmark**: `python benchmarks/run_benchmarks.py --rows 200000 --dim 768 --nlist 1024`
7. **Build the Fabric wheel** (Linux x86_64, manylinux_2_28):
   ```bash
   maturin build --release --manylinux 2_28 --out dist      # on Linux
   # or anywhere with Docker:
   docker run --rm -v "$PWD/../..":/io -w /io/experiments/performance ghcr.io/pyo3/maturin build --release --manylinux 2_28 --out dist
   pip wheel --no-deps -w dist ../..                          # the root fabric_vecindex wheel
   ```
8. **Release**: push a tag `perf-v0.1.0` → CI builds, tests on Python 3.10–3.13, attaches the wheels + SHA256SUMS + build
   provenance to a GitHub release, and (optionally) copies them to `Files/wheels/` in your Fabric lakehouse.
   See [docs/04-cicd-github.md](docs/04-cicd-github.md).

## Quick start — in Fabric (index and search)

Full guide: [docs/05-deploy-and-use-in-fabric.md](docs/05-deploy-and-use-in-fabric.md).

1. Upload `fabric_vecindex-*.whl` and `fvx_perf-*.whl` to the lakehouse folder **Files/wheels/**.
2. Import the notebooks from `notebooks/` and make sure each one's language is **Python** (not PySpark); attach the lakehouse as default.
3. Run **00_setup_and_check**: shows `backend: rust`, CPU features, a preflight of your source table (dimension, Change Data Feed, deletion vectors) and a kernel benchmark.
4. Fill in the parameters cell (workspace and lakehouse **GUIDs**, table, columns, `VECTOR_CODEC`), run **01_full_index**.
5. Schedule **02_incremental_index** (every 5–60 min) and **04_maintenance_auto_reindex** (hourly/daily).
6. Search with **03_search** — on the Delta index, or `store.load_in_memory()` for millisecond queries.
7. Before changing codec or truncation, run **05_validation** part C on your own embeddings.

In code:
```python
import fvx_perf
from fvx_perf import FastLakehouseStore, PerfConfig, tables_uri
from fabric_vecindex import IndexConfig
from fabric_vecindex.manager import VectorIndexManager

fvx_perf.accelerate()                                     # Rust kernels everywhere in fabric_vecindex
# Supply your deployment's non-expiring writer exclusion context factory (see doc 05).
store = FastLakehouseStore(tables_uri("<workspace-id>", "<lakehouse-id>"), "docs",
                           writer_coordinator=coordinate_writer,
                           perf=PerfConfig(vector_codec="int8"))        # 4x smaller, rescored with a bf16 copy
mgr = VectorIndexManager(store, IndexConfig(metric="cosine", build_effort="balanced"))
mgr.full_index()
mgr.search(query_embedding, k=10)                          # Delta index + fresh tail
store.load_in_memory().search(query_embedding, k=10)       # in-RAM, compressed
```

## When to use this instead of the root Spark notebooks

* **Use it** for Lakehouse tables up to roughly 20–50 M vectors (whatever one 64-vCore / 512 GB session can stream),
  when Spark start-up time and cluster cost dominate, or when you want compressed storage / in-memory search.
* **Stay on Spark** for larger tables, when the source table must keep deletion vectors and delta-rs on your runtime
  cannot read them, or when other Spark jobs must read the index table (use `vector_codec="float32"` to keep the
  Spark-readable `embedding array<float>` column).
* **Eventhouse**: keep the root package (search runs in KQL). You can still call `fvx_perf.accelerate()` in the root
  notebooks to speed up training and health checks.

## Documentation

| Doc | Contents |
|---|---|
| [01-architecture](docs/01-architecture.md) | components, data flow, file layout of the index, why each step is faster |
| [02-developer-setup](docs/02-developer-setup.md) | dependencies per OS, editor setup, environment variables |
| [03-build-test-and-package](docs/03-build-test-and-package.md) | compile, test, benchmark, build wheels, CPU targets |
| [04-cicd-github](docs/04-cicd-github.md) | the workflow job by job, branch protection, releases, OIDC deploy to OneLake, supply chain |
| [05-deploy-and-use-in-fabric](docs/05-deploy-and-use-in-fabric.md) | install, parameters, indexing, partial indexing, search, maintenance, troubleshooting |
| [06-codecs-and-truncation](docs/06-codecs-and-truncation.md) | float32 / bf16 / f16 / int8 / binary, rescoring, oversampling, truncation, measured recall |
| [07-benchmarking-and-acceptance](docs/07-benchmarking-and-acceptance.md) | how to measure, what to record, go / no-go criteria |
| [08-limitations-and-risks](docs/08-limitations-and-risks.md) | deletion vectors, delta-rs versions, what is not done yet |

The plan this implements: [../../docs/09-rust-native-lakehouse-plan.md](../../docs/09-rust-native-lakehouse-plan.md).
