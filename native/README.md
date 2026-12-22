# fabric-search-native

Optional Rust kernels for [`fabric-search`](../README.md): normalisation, assignment of vectors to clusters, the
compressed vector formats and scoring. `fabric-search` uses them when this package is installed and NumPy otherwise; the
results are the same. There is nothing to configure.

```bash
pip install fabric_search_native-1.0.0b1-*.whl        # Linux x86_64, Python 3.10 or later
python -c "from fabric_search.indexing import backend_info; print(backend_info())"
```

`FVX_FORCE_NUMPY=1` turns the Rust kernels off.

They speed up training, health checks and searches in memory. Searches in an Eventhouse run in KQL and do not use them.

## Contents

| Path | |
|---|---|
| `crates/fvx-core` | the kernels, without Python |
| `crates/fvx-py` | PyO3 bindings: the module `fabric_search_native`, one abi3 wheel for every Python version |
| `Cargo.toml`, `rust-toolchain.toml`, `deny.toml` | workspace, pinned toolchain, licence and advisory rules |

The NumPy versions are in `src/fabric_search/_native/_reference.py`, and `tests/test_native.py` compares the two.

## Build

Rustup installs the pinned toolchain on first use.

```bash
cargo test -p fvx-core --release
maturin develop --release                                  # into the active virtual environment
cd .. && python -m pytest -q tests/test_native.py
```

## Guides

| | |
|---|---|
| [Architecture](../docs/native/01-architecture.md) | the Lakehouse store without Spark: data flow, table layout |
| [Developer setup](../docs/native/02-developer-setup.md) | tools per operating system, environment variables |
| [Build, test and package](../docs/native/03-build-test-and-package.md) | wheels, CPU targets, versions |
| [CI/CD](../docs/native/04-cicd-github.md) | jobs, releases, deployment to a Lakehouse |
| [Use in Fabric](../docs/native/05-deploy-and-use-in-fabric.md) | notebooks, parameters, schedules, troubleshooting |
| [Codecs and truncation](../docs/native/06-codecs-and-truncation.md) | sizes and measured recall |
| [Benchmarks](../docs/native/07-benchmarking-and-acceptance.md) | what to measure |
| [Limits](../docs/native/08-limitations-and-risks.md) | deletion vectors, scale, open work |
