# 04 · CI/CD on GitHub

Workflow: `.github/workflows/ci.yml`. It runs on pull requests, pushes to `main`, tags `v*`, and manually.

## Jobs

| Job | What it proves |
|---|---|
| `test` (Python 3.10 to 3.13) | unit tests on the NumPy path, with real Delta tables through delta-rs and DuckDB in a temporary folder; the offline samples run |
| `client-only` | the search client imports without any third-party package |
| `generated` | the KQL file and the notebooks match their generators; every action is pinned to a commit |
| `spark` | the Lakehouse store and the Spark search engine on Spark 4.0 with Delta 4.0 |
| `rust` | `cargo fmt --check`, `clippy -D warnings`, `cargo test -p fvx-core`, a kernel benchmark |
| `supply-chain` | `cargo deny`: allowed licences, no known advisories, no unknown registries or git sources |
| `wheels` | builds `fabric-search` and `fabric-search-native` (abi3, manylinux_2_28, x86_64) |
| `wheel-test` (Python 3.10 to 3.13) | the tests against the installed wheels, with the Rust module, which must load |
| `release` (tags `v*`) | SHA256SUMS, build provenance, GitHub release with the wheels |
| `deploy-fabric` (tags, when `FABRIC_WORKSPACE_ID` is set) | OIDC sign-in and AzCopy to `<lakehouse>/Files/wheels/` |

## Branch protection (recommended)

On `main`: require a pull request, require the checks `rust`, `supply-chain`, `test` and
`wheel-test`, `spark`, `generated` to pass, require branches to be up to date, block force-push. Add `CODEOWNERS` for
`native/crates/**` so Rust changes get a Rust reviewer.

## Releasing

```bash
# set the version in the four places listed in guide 03, then merge
git tag v1.0.0b1 && git push origin v1.0.0b1
```
The release job attaches both wheels,
`SHA256SUMS`, and a provenance attestation (`gh attestation verify <wheel> --repo <org>/<repo>`).

## Deploying wheels to Fabric automatically (optional)

1. Create an app registration (or user-assigned managed identity) and add a **federated credential** for
   `repo:<org>/<repo>:environment:fabric-dev`. No client secret is stored in GitHub.
2. Fabric admin portal: allow service principals to use Fabric APIs / OneLake for a security group containing the identity.
3. Give the identity **Contributor** on the target workspace.
4. In GitHub, create environment `fabric-dev` with required reviewers, and repository/environment **variables**
   `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `FABRIC_WORKSPACE_ID`, `FABRIC_LAKEHOUSE_ID` (GUIDs).
5. On the next `v*` tag, after approval, AzCopy writes the wheels to
   `https://onelake.blob.fabric.microsoft.com/<ws>/<lakehouse>/Files/wheels/` (the `--trusted-microsoft-suffixes`
   flag is required for OneLake). Notebooks pick them up on their next run.

Promote dev → test → prod with one environment per workspace (each with its own reviewers), or with Fabric
deployment pipelines for the notebooks and this job for the wheels.

## Best practices built in, and the ones to add

Built in:
* third-party actions pinned to commit SHAs (`tools/pin_actions.py`)
* least-privilege `permissions:` per job; OIDC instead of secrets; environment approval before deployment
* toolchain pinned (`rust-toolchain.toml`), `Cargo.lock` committed for reproducible builds
* caches (`Swatinem/rust-cache`, pip) keyed on lock files; `concurrency` cancels superseded runs
* tests run against the **installed wheel**, not just the source tree; native module load is a hard gate
* checksums and build provenance on every release; Dependabot for cargo, pip and actions (`.github/dependabot.yml`)

Add when the repository is public or production-bound:
* `cargo audit` / `pip-audit` on a schedule, CodeQL for Python, secret scanning + push protection
* a nightly job that runs `benchmarks/run_benchmarks.py` at a fixed size and fails on > 20 % regression vs the last release
* an SBOM (`cargo cyclonedx`, `cyclonedx-py`) attached to releases
