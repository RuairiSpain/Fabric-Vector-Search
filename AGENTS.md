# Instructions for coding agents

`fabric-search` is a Python library for vector, keyword and hybrid search over a Microsoft Fabric Eventhouse or
Lakehouse. Start with `README.md` and `docs/search/README.md`. Open work is in `HANDOVER.md`.

## Decisions of the owner

Do not reverse these without asking.

- **Direct only.** The clients talk to the Eventhouse. No HTTP server, MCP endpoint or Azure AI Search connection.
- **One package**, `fabric_search`, with Azure SDK naming: `*Client`, `create_`/`get_`/`list_`/`delete_`, `begin_` for
  long jobs, async twins in `fabric_search.aio`. No compatibility imports for the 0.x packages.
- **Small public API.** Names without an underscore, listed in `__all__`, are public. `fabric_search.indexing` is the
  only public way to the indexing code. Do not expose kernels, codecs, KQL builders or table I/O.
- **Custom skills are Python functions** marked `@skill`. Shaper, Merge and Conditional skills were dropped on purpose.

## Rules the code must keep

**Security**
- A user argument (`user_id`, `user_token`, `user_assertion`) without a value is an error. A search never falls back to
  the identity of the application.
- Check the user before the question reaches any model. A model never sees or chooses an identity.
- Tokens go only to hosts approved with `trust_kusto_hosts` or an allow list. Do not derive the approval from the
  endpoint, a pipeline parameter or an environment variable.
- Values in KQL are escaped or passed as parameters, and field names are checked against the index.
- Vector index tables hold no permission data. Under row-level security only `full_access_ids` may read them, and a
  query that runs as the user compares the source rows exactly. Do not make them readable for users.
- An Eventhouse refuses an update policy together with row-level security, so protected indexes use
  `assign_mode="scheduled"`.

**Data safety**
- An Eventhouse has no atomic replacement of a row. Replacing or merging single documents, and deleting old data keys,
  are blocked on purpose. `build_index` fills a new table and swaps it in.
- When the outcome of a command is unknown, drop nothing.

**Stored data stays readable**
- Do not rename tables, KQL functions, the hidden `fvs_` columns, the registry `FvsRegistry` or the `fvsenc:` format.
- `_legacy.py` reads definitions saved by 0.3. `tests/data/definitions_0_3.json` is real old output; do not edit it.

**Dependencies**
- `fabric_search`, `.indexes`, `.knowledgebases` and `.aio` import with the standard library only. Import NumPy, pandas,
  Spark and azure-identity inside functions. Rust kernels are optional and must give the same results as NumPy.

## Where things are

| Path in `src/fabric_search` | |
|---|---|
| `_search_client.py`, `_runtime.py` | `SearchClient`, and identity and policy per request |
| `indexes/` | `SearchIndexClient`, the registry and the models |
| `knowledgebases/`, `aio/` | knowledge bases; async clients |
| `_query/` | filters, Lucene, analyzers, plan, fusion, reranking |
| `_engines/` | Eventhouse, in-memory and Spark engines; KQL text |
| `_ingest/` | `build_index`: readers, skills, embedding reuse, swap |
| `_indexing/`, `_native/` | vector index training and stores; Rust or NumPy kernels |
| `_security/` | permissions, row-level security, encryption |
| `_setup.py` | options, alias files, environment variables |

The Rust source is in `native/`.

## Checks

```bash
python -m pip install numpy pandas pytest "cryptography>=42" "deltalake>=1.0" "duckdb>=1.1" "pyarrow>=15"
python -m pytest -q tests
python tools/render_kql.py --check
python tools/pin_actions.py --check
```

- `tests_spark` needs Java 17 or 21, `pyspark==4.0.1` and `delta-spark==4.0.0`, and takes several minutes.
- Rust, in `native/`: `cargo fmt --all -- --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`,
  `cargo test --locked -p fvx-core --release`.
- CI (`.github/workflows/ci.yml`) also tests Python 3.10 to 3.13 and the installed wheels.

## Working rules

- Fix the cause of a failing test. Do not skip, loosen or delete a test to make CI pass.
- Tests must give the same result in every process: use `zlib.crc32`, not `hash()`, for stand-in data.
- Python 3.10 is supported: no nested quotes of the same kind in f-strings.
- Notebooks and `kql/eventhouse_objects_example.kql` are generated. Edit the scripts in `tools/` and run them.
- A new feature needs a row in `docs/search/12-feature-matrix.md` that names its test. `tests/test_docs.py` checks this,
  and that the code, imports and links of the guides work.
- A new option goes into `DEFAULT_OPTIONS`, `docs/search/09-configuration.md` and the full alias template.
- Pin GitHub Actions to commit SHAs. No secrets in code, options, alias files or notebooks.
- Write docs in plain, literal language. State what was not tested on live Fabric.
- Work on a branch and open a draft pull request. The owner merges.
