# 03 · Build, test and package

All commands run in `experiments/performance` unless noted.

## 1. Rust

```bash
cargo fmt --all -- --check                               # formatting
cargo clippy --workspace --all-targets -- -D warnings    # lints (fails on any warning)
cargo test -p fvx-core --release                         # unit tests (no Python needed)
cargo run --release -p fvx-core --example kernels -- 200000 384 1024   # raw kernel timings
```
`fvx-py` has no Rust tests of its own: it is tested from Python (parity tests), because linking a PyO3 test binary
needs a Python library.

## 2. Python extension (development build)

```bash
maturin develop --release        # builds fvx_perf._native into the active venv (~1 min first time, seconds after)
python -m pytest -q tests        # TestNativeParity now runs too (it is skipped without the module)
FVX_FORCE_NUMPY=1 python -m pytest -q tests    # same tests on the NumPy fallback
```
Always use `--release` for anything you time: debug builds are 10-50× slower.

## 3. Benchmarks

```bash
python benchmarks/run_benchmarks.py --rows 200000 --dim 768 --nlist 1024 --truncate 256 512
FVX_FORCE_NUMPY=1 python benchmarks/run_benchmarks.py --rows 200000 --dim 768 --nlist 1024
```
Results go to `benchmarks/results/*.csv`. See doc 07 for what to record.

## 4. Wheels for Fabric

Fabric runs Linux x86_64. Build one **abi3** wheel (works on every CPython ≥ 3.10) for **manylinux_2_28**:

```bash
maturin build --release --manylinux 2_28 --out dist                 # on a Linux x86_64 machine
# macOS / Windows / any machine with Docker:
docker run --rm -v "$(pwd)/../..":/io -w /io/experiments/performance \
  ghcr.io/pyo3/maturin build --release --manylinux 2_28 --out dist
pip wheel --no-deps -w dist ../..                                    # root package wheel (pure Python)
ls dist/   # fvx_perf-0.1.0-cp310-abi3-manylinux_2_28_x86_64.whl  fabric_vecindex-0.2.1-py3-none-any.whl
```

Check the wheel before shipping:
```bash
python -m pip install dist/*.whl
python -c "import fvx_perf, sys; print(fvx_perf.backend_info()); sys.exit(not fvx_perf.native_available())"
FVX_TEST_INSTALLED=1 python -m pytest -q tests
```

## 5. CPU targets

The release wheel targets the x86-64 baseline so it loads on any Fabric node. Fast paths still used:
* `matrixmultiply` (assignment GEMM) detects AVX / FMA at runtime.
* The other loops are written for auto-vectorisation (8 accumulators) and get SSE2 on the baseline.

Optional, only after confirming the Fabric CPU in notebook 00 (`cpu_features`):
```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" maturin build --release --manylinux 2_28 --out dist-v3   # AVX2 + FMA + POPCNT
```
A v3 wheel crashes (illegal instruction) on a CPU without AVX2. Ship it only as a separate, clearly named build, or
add runtime dispatch (`multiversion` crate) first — listed as a follow-up in doc 08.

## 6. Versioning

* `version` in `Cargo.toml` (workspace) and `pyproject.toml` must match; CI fails the import check otherwise
  (`_native.__version__` is the Cargo version).
* Semantic versioning; record changes in the root `CHANGELOG.md` under "experiments/performance".
* Tag `perf-vX.Y.Z` to release.
