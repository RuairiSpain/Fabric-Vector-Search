# 04 · CI/CD on GitHub

Workflow: `.github/workflows/perf-native.yml` (repository root — GitHub only runs workflows from there).
It triggers on pull requests and pushes to `main` that touch `experiments/performance/**`, `src/**` or the workflow,
on tags `perf-v*`, and manually.

## Jobs

| Job | Runs on | What it proves |
|---|---|---|
| `rust` | every PR / push | `cargo fmt --check`, `clippy -D warnings`, `cargo test -p fvx-core`, kernel smoke benchmark |
| `supply-chain` | every PR / push | `cargo deny`: licences in the allow-list, no known advisories, no unknown registries / git sources |
| `python-fallback` | Python 3.10 / 3.11 / 3.12 | root package tests + experiment tests on the NumPy path, **including real Delta tables via delta-rs + DuckDB in a temp folder** |
| `wheels` | after the two above | maturin builds `fvx_perf` (abi3, manylinux_2_28, x86_64); pip builds the root wheel; uploaded as artifact `wheels` |
| `wheel-test` | Python 3.10 – 3.13 | installs the wheels, **fails if the native module does not load**, runs all tests against the installed wheels (Rust == NumPy parity included), records benchmarks as artifacts |
| `release` | tags `perf-v*` | SHA256SUMS, build provenance attestation, GitHub release with the wheels |
| `deploy-fabric` | tags, when `FABRIC_WORKSPACE_ID` is set | OIDC login, AzCopy to `<lakehouse>/Files/wheels/` |

## Branch protection (recommended)

On `main`: require a pull request, require the checks `rust`, `supply-chain`, `python-fallback (3.12)` and
`wheel-test (3.12)` to pass, require branches to be up to date, block force-push. Add `CODEOWNERS` for
`experiments/performance/crates/**` so Rust changes get a Rust reviewer.

## Releasing

```bash
# bump version in experiments/performance/Cargo.toml AND pyproject.toml (and the root package if it changed)
git commit -am "fvx_perf 0.2.0"
git tag perf-v0.2.0 && git push origin perf-v0.2.0
```
The release job attaches `fvx_perf-0.2.0-cp310-abi3-manylinux_2_28_x86_64.whl`, `fabric_vecindex-*.whl`,
`SHA256SUMS`, and a provenance attestation (`gh attestation verify <wheel> --repo <org>/<repo>`).

## Deploying wheels to Fabric automatically (optional)

1. Create an app registration (or user-assigned managed identity) and add a **federated credential** for
   `repo:<org>/<repo>:environment:fabric-dev`. No client secret is stored in GitHub.
2. Fabric admin portal: allow service principals to use Fabric APIs / OneLake for a security group containing the identity.
3. Give the identity **Contributor** on the target workspace.
4. In GitHub, create environment `fabric-dev` with required reviewers, and repository/environment **variables**
   `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `FABRIC_WORKSPACE_ID`, `FABRIC_LAKEHOUSE_ID` (GUIDs).
5. On the next `perf-v*` tag, after approval, AzCopy writes the wheels to
   `https://onelake.blob.fabric.microsoft.com/<ws>/<lakehouse>/Files/wheels/` (the `--trusted-microsoft-suffixes`
   flag is required for OneLake). Notebooks pick them up on their next run.

Promote dev → test → prod with one environment per workspace (each with its own reviewers), or with Fabric
deployment pipelines for the notebooks and this job for the wheels.

## Best practices built in, and the ones to add

Built in:
* least-privilege `permissions:` per job; OIDC instead of secrets; environment approval before deployment
* toolchain pinned (`rust-toolchain.toml`), `Cargo.lock` committed for reproducible builds (commit it after the first build)
* caches (`Swatinem/rust-cache`, pip) keyed on lock files; `concurrency` cancels superseded runs
* tests run against the **installed wheel**, not just the source tree; native module load is a hard gate
* checksums and build provenance on every release; Dependabot for cargo, pip and actions (`.github/dependabot.yml`)

Add when the repository is public or production-bound:
* pin third-party actions to commit SHAs (Dependabot keeps them updated)
* `cargo audit` / `pip-audit` on a schedule, CodeQL for Python, secret scanning + push protection
* a nightly job that runs `benchmarks/run_benchmarks.py` at a fixed size and fails on > 20 % regression vs the last release
* an SBOM (`cargo cyclonedx`, `cyclonedx-py`) attached to releases
