# 02 · Developer setup

## Required

| Tool | Version | Why | Install |
|---|---|---|---|
| Rust (rustup) | toolchain pinned in `rust-toolchain.toml` (1.83.0, with rustfmt + clippy) | compiles `fvx-core` / `fvx-py` | https://rustup.rs — rustup installs the pinned toolchain on first `cargo` call in this folder (`rustup toolchain install` forces it) |
| Python | 3.10, 3.11 or 3.12 (Fabric Python notebooks); 3.13 is also tested for Spark Runtime 2.0 | package, tests, notebooks | python.org, pyenv, or your OS package manager |
| maturin | ≥ 1.7, < 2 | builds the PyO3 extension and the wheel | `pip install "maturin>=1.7,<2"` (included in the `dev` extra) |
| C linker | — | Rust links the extension module | Linux: `sudo apt install build-essential`; macOS: `xcode-select --install`; Windows: Visual Studio Build Tools, workload "Desktop development with C++" |

## Python packages

* Runtime: `numpy`, `pandas`, and `fabric-search` itself (`pip install -e .` from the repository root).
* Lakehouse I/O outside Fabric: `deltalake ≥ 1.0`, `duckdb ≥ 1.1`, `pyarrow ≥ 15` (extra `[lakehouse]`). In Fabric
  these are **preinstalled**; the wheels deliberately do not depend on them so it never replaces Fabric's copies.
* Development: `pytest`, `maturin`, `nbformat` (extra `[dev]`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,lakehouse]"                      # fabric-search, from the repository root
(cd native && maturin develop --release)              # fabric-search-native: compiles the Rust module
python -c "from fabric_search.indexing import backend_info; print(backend_info())"   # expect backend 'rust'
```

## Optional

| Tool | Use |
|---|---|
| Docker | build manylinux wheels on macOS / Windows (`ghcr.io/pyo3/maturin`) |
| cargo-deny (`cargo install cargo-deny`) | licence / advisory check locally, same as CI |
| cargo-nextest | faster Rust test runs |
| VS Code + rust-analyzer + Python + Jupyter extensions | editing; open `native` as the Rust workspace root |
| Fabric VS Code extension | run the notebooks against a workspace from VS Code |

## Environment variables

| Variable | Effect |
|---|---|
| `FVX_FORCE_NUMPY=1` | ignore the compiled module (A/B tests, troubleshooting) |
| `RAYON_NUM_THREADS=n` | Rust thread pool size (or `DeltaStoreConfig(threads=n)` before the first kernel call) |
| `FABRIC_SEARCH_TEST_INSTALLED=1` | tests import the installed wheels instead of the source tree (CI wheel job) |
| `RUSTFLAGS="-C target-cpu=..."` | see CPU targets in doc 03 — do not use `native` for wheels you ship |

## Repository conventions

* Every Rust kernel has a NumPy twin in `src/fabric_search/_native/_reference.py` **with identical rounding rules**; change both
  together and extend `TestNativeParity`.
* Rust: `cargo fmt`, clippy with `-D warnings`, no `unsafe` except the documented `sgemm` call, no panics on user input
  (return `FvxError`, surfaced in Python as `ValueError`).
* Python: no new hard dependencies; Fabric-preinstalled libraries are imported lazily inside functions.
* Notebooks are generated: edit the `tools/build_*notebooks.py` script, then run it; never hand-edit the `.ipynb` files.
