# Changelog
## 1.0.0b1 (unreleased)

- **Cheaper builds.** `build_index` caches new embeddings while it runs, not only at the end, and `train="auto"` skips training below 50,000 documents instead of reporting a failed training.One package, `fabric-search`, replaces `fabric-vecindex`, `fabric-vecsearch-preview` and `fvx-perf`. The API changed and there are no compatibility imports; see [Migration](docs/search/13-migration.md). Existing indexes keep working without a rebuild.
- **API.** `SearchClient`, `SearchIndexClient` and `KnowledgeBaseClient`, with async versions in `fabric_search.aio` and index training in `fabric_search.indexing`. Smaller models: one `VectorQuery`, `VectorSearchProfile`, `SemanticConfiguration` and `ScoringFunction`. `odata()` inserts values into filters.
- **Ingestion.** `build_index` replaces indexers and skillsets. It fills a new table and swaps it in at once, embeds only changed text, and runs Python functions marked with `@skill`.
- **Identity.** `user_id=` filters by a user's permissions with the application's identity; `user_token=` and `user_assertion=` run the query as the user. A user argument without a value is an error and never searches as the application.
- **Row-level security (breaking).** Users can no longer read the vector index tables, whose rows carried no permissions; their queries compare the rows they may read. Groups and sensitivity labels are enforced by the Eventhouse too. Run `enable_row_level_security` again after the upgrade.
- **Samples and guides** for a Foundry hosted agent and for a private network.
- **Fixes.** `OnBehalfOf(client_certificate_path=)` passed the path to azure-identity instead of the certificate. `relevance_report` measures keyword search also on indexes whose default is hybrid.
- **Removed.** Connections to Azure AI Search, the HTTP server and its MCP endpoint, Shaper, Merge and Conditional skills, and the preview switch.
## Unreleased
### Review fixes: Lakehouse overwrite, Eventhouse clean-up, CI
- **Lakehouse source overwrite.** In `cdf` mode, overwriting the source with the same ids no longer makes `search`, `incremental_index` and `maintain` fail: a delete plus one insert in one commit is an update. An id with several new rows in one commit is left out and reported instead of blocking every search (Spark and Spark-free stores).
- **Lakehouse deletes.** In `column` and `antijoin` mode, search no longer returns rows deleted from the source before `maintain()` ran. This costs one extra Spark job per search.
- **Eventhouse version clean-up.** `keep_versions` now works: older published versions are dropped after a rebuild. Before, they were never deleted. `VectorStore.rollback_generations` is replaced by `published_versions`, `supports_rollback_retention` by `tracks_published_versions`.
- **Eventhouse invalid vectors.** A few bad vectors no longer stop indexing: they are set aside, their older index rows are removed, and they are logged. Many at once still stop the job.
- **Malformed vectors** in the training or drift sample are left out (both Spark stores).
- **Lease renewal.** A running job renews its lease, so builds longer than `lock_ttl_minutes` no longer fail.
- **`IndexConfig.watermark_lag_minutes`** now sets the store's lag; its default is `None` (keep the store's setting). The `tune_nprobe` log entry records the new value and the previous one.
- **Python 3.10 and 3.11.** The preview SDK imports again (f-strings that needed 3.12), and timestamps with seven fraction digits parse on 3.10.
- **experiments/performance.** Works with DuckDB 2.x; the index stays sorted by `cluster_id` with deltalake 1.4 and later (written in chunks, one commit each); PyO3 and rust-numpy 0.29 (RUSTSEC-2025-0020, RUSTSEC-2026-0177); `Cargo.lock` is committed.
- **CI.** New `core` workflow: unit tests on 3.10 to 3.13, generated files, action pins, and the Lakehouse store on real Spark and Delta (`tests_spark/`). All actions are pinned to commit SHAs. The README describes building the wheel, since no release is published.
### fabric_vecindex 0.2.1: remaining review items
- **JSON.** State and log details are written with `allow_nan=False`; NaN and infinity become `null` (`state.to_json`), so the KQL and Delta rows always hold valid JSON.
- **Eventhouse identity (breaking).** `cluster_uri` must be an HTTPS origin with an exact operator-approved hostname in `trusted_hosts=`, including when using a custom token provider. Cluster-scoped identity is the default; the `kusto` compatibility fallback is opt-in.
- **Eventhouse duplicates.** `maintain()` collapses duplicate index rows per id to the newest (`collapse_duplicates`, reported as `duplicate_ids_compacted`).
- **Eventhouse layout (opt-in).** `EventhouseStore(partition_by_cluster=True)` gives new index versions a string `cluster_key` with a hash partitioning policy. Search still uses numeric `cluster_id`; key-based pruning is pending live validation of the generation-wide key invariant.
- **Arrow.** Every Spark-to-pandas transfer goes through `spark_common.to_pandas`, which turns on Arrow (with the fallback kept on).
- **Lakehouse search cost.** One scoring job for the probed lists and the unindexed tail together; the change feed read is cached per source version; `source_version_cache_seconds=` can skip the Delta version check for a short time.
- **Spark-free store (experiments/performance).** Lease (append a claim, earliest live claim wins), `delete_ids`, `reconcile_deletes`, `list_versions`, NaN-safe log.
- `kql/eventhouse_objects_example.kql` shows the duplicate collapse and the partitioned layout. `tools/pin_actions.py` pins workflow actions to commit SHAs (run it where `gh` is signed in). 7 new tests in `tests/test_core.py` (42), 1 in `experiments/performance/tests` (26).
### experiments/search-preview 0.9.0a1: remaining review items
- **Data-key rotation.** `SearchIndexClient.fabric_rotate_data_key(reencrypt=False)` adds a key for future writes; in-place re-encryption and retirement are rejected. Historical wrapped keys stay available for older ciphertext; this is not erasure. `fabric_rotate_encryption_key()` re-wraps keys without changing their data keys.
- **SDK Eventhouse identity (breaking).** Approve exact DNS hostnames with `trust_kusto_hosts()` in trusted startup code. The cluster-specific scope is the default. Using `KUSTO_SCOPE` requires separate operator approval on that host and an explicitly selected API audience.
- **BM25 with trimming.** The average document length is computed over the visible rows inside the query when security trimming applies.
- **Predicates.** `check_where` moved to `documents/_where.py` and also guards the indexer's `fabricEventhouseTable` `container.query`. The lists of `in`, `!in`, `has_any`, `has_all` must hold literals.
- **Build claims.** Registry history is ordered by ingestion time, then etag, so ties have one winner for every reader.
- 10 new tests (test_review_fixes 23, test_sdk_tiers 30).
### fabric_vecindex 0.2.0: fixes from the security and reliability review
- **One job at a time.** `full_index`, `incremental_index`, `maintain` and `delete_ids` take a lease (`<src>_VecLock` in the Eventhouse, `<src>_veclock` Delta table in the Lakehouse); a second job raises `IndexBusyError`. TTL `VectorIndexManager(lock_ttl_minutes=240)`.
- **No lost updates.** State is written only if the active version is still the one the job started from (`StaleStateError` otherwise). A full build does not activate if another version was activated meanwhile.
- **Clean retries.** Eventhouse version tables are dropped and recreated at the start of each build; new versions are numbered above every version that exists (failed ones included); the active version can never be recreated or dropped.
- **Deletes.** Search never returns ids that left the source (Eventhouse search function and Lakehouse search check the source). `maintain()` removes orphaned index rows in both stores; `mgr.delete_ids(ids, purge=)` removes ids now (Eventhouse `.purge` for erasure). New index tables copy the source table's retention policy.
- **Updated rows.** Rows changed after the watermark replace their stale index entry in search results (Eventhouse tail excludes stale index rows; Lakehouse anti-joins changed ids). Duplicate index rows are collapsed by `indexed_at`.
- **Ingest mode.** The catch-up after enabling the update policy runs once, and the watermark is moved back to the policy time if needed, so rows ingested around activation are neither skipped nor indexed twice.
- **Memory.** Training samples are capped before collection to the driver (`_sample_budget`).
- **Lakehouse.** Table and column names are validated and back-quoted in every SQL statement. A vacuumed Change Data Feed range triggers a rebuild (`ChangeFeedUnavailable`) instead of failing every run. `change_lookback_minutes` for column mode. Search caches the active state for `state_cache_seconds`.
- **Eventhouse.** KQL names and string literals are escaped in one place (`kql.s`, `kql.check_name`); the update policy JSON is built with `json.dumps`. Bulk writes go in hash batches of `write_batch_rows`, each with a fresh token. Token audience falls back from the cluster URI to `kusto`. `read_state` only treats "table not found" as "no state".
- **Metrics.** Recall@k and nprobe tuning exclude the query's own row, so recall is no longer overstated. Health queries come from corpus rows.
- `tools/render_kql.py` generates `kql/eventhouse_objects_example.kql` (CI checks it is current). Notebook 02 skips cleanly when another job holds the lease. 12 new tests (35 in `tests/test_core.py`).
### experiments/search-preview 0.8.0a1: fixes from the security reviews (PREVIEW)
Breaking: `SearchApp` needs `authorize=` (or `allow_anonymous=True`); env files accept only `FVS_*` names;
Azure OpenAI / AI Services calls go only to Azure hosts unless a host is trusted in code.

Round 2 (configuration from env files, variables and alias files):
- **Env files.** `load_env_file` accepts only `FVS_*` names, plus `AZURE_CLIENT_ID` / `AZURE_TENANT_ID` when passed in `allow=`. Proxy, TLS (`SSL_CERT_FILE`, CA bundles), interpreter, loader and Azure secret / identity-endpoint variables are always refused, as is `FVS_ENV_FILE` inside a file. The whole file is validated before anything is set. An unquoted value containing ` #` is an error instead of being cut off.
- **Endpoints.** Every call that attaches a Cognitive Services token (embedding vectorizers and skills, AI Vision, chat reranker, LLM client) requires https on `*.openai.azure.com`, `*.cognitiveservices.azure.com`, `*.services.ai.azure.com` or a sovereign-cloud equivalent; `credentials.trust_cognitive_hosts()` adds a gateway in code. `SearchTable` also requires the Eventhouse URI to be a Kusto host (`trust_kusto_hosts()` in code) and the webApi reranker URL to be https. There is no variable or option to widen these lists.
- **`source.where`** must be a single predicate: pipes, `;`, braces, line breaks and table references (`union`, `join`, `toscalar`, `cluster()`, `database()`, …) are refused, string literals included verbatim strings are handled (`check_where`).
- **Build ownership.** `build()` refuses an index whose saved definition differs in table, key, text, source type, resolved source location or `FVS_ENV`. Builds record a claim (registry kind `searchTableBuild`, 4 h expiry); only the earliest live claim proceeds, so two concurrent builds of one index cannot both write it. Definitions now save `source_location`.
- **Alias files.** More than one candidate file in a discovery group is an error; the file used is logged. Aliases that share a variable prefix are an error.
- **Precedence.** `FVS_EVENTHOUSE`, `FVS_DATABASE`, `FVS_WORKSPACE` and `FVS_LAKEHOUSE` beat values in the alias file, with a warning; per-alias variables and code arguments still win.
- **Cascades.** `CascadeReranker` is `context_dependent`, so `CachedReranker` caches it per window.
- `check_environment` recognises per-alias variables of aliases it was not asked about. 10 new tests in `tests/test_simple.py` (51).

Round 1:
- **Key Vault.** A wrapped key's `kid` must be https, on exactly the configured vault host, and name the configured key; the vault URI must be https. The Key Vault token is never sent elsewhere.
- **Data key.** A new data key is created only when encrypting into an empty index, never to decrypt; registry read errors (including 401/403) are raised instead of being read as "no key". Concurrent first writers adopt the stored key. `fabric_rotate_encryption_key` re-wraps the existing key and fails if none exists.
- **Reference server (`SearchApp`).** `authorize=` is required unless `allow_anonymous=True`; writes and the index definition need `authorize_write=`; `max_body_bytes` (413); `allowed_origins` (403 for other `Origin` values); `debug` ignored unless `allow_debug=True`; `$count` is security-trimmed. The sample compares keys with `hmac.compare_digest` and separates query and admin keys.
- **Custom Web API vectorizer.** URL must be https; the token audience (`authResourceId`) must be an `api://` URI, an application id, or the API's own origin, so a token for Graph, ARM, Key Vault or Storage is never minted for it; optional host allowlist (`QueryVectorizer.webapi_allowed_hosts`).
- **HTTP.** Requests that carry `Authorization`, `api-key` or `x-ms-query-source-authorization` are refused over plain http, except to localhost.
- **Labels.** Index option `fabric_sensitivity_label_unlabeled="deny"` hides documents with no label.
- **BM25.** Document counts and term frequencies are computed over the documents the caller may read, in both engines, so scores do not reveal hidden documents.
- `_kql.q()` rejects backslashes and control characters. 14 new tests (`tests/test_review_fixes.py`).
- CI: dependabot covers pip for `/` and `/experiments/search-preview`; workflows carry a note on pinning actions by commit SHA.
### experiments/search-preview 0.7.0a1: environment variables for deployments (PREVIEW)
- Deployment variables (`ENV_OPTIONS`): `FVS_EVENTHOUSE`, `FVS_DATABASE`, `FVS_INDEX_SUFFIX`, `FVS_WORKSPACE`, `FVS_LAKEHOUSE`, `FVS_AOAI_ENDPOINT`, `FVS_EMBEDDING_DEPLOYMENT` / `_MODEL` / `_DIMENSIONS`, `FVS_BUILD_EFFORT`, `FVS_SEARCH_EFFORT`, `FVS_INDEX_TRAIN`, `FVS_REINDEX_POLICY`, `FVS_RERANKER_*`, `FVS_AUTH_MODE`, `FVS_CLIENT_ID`, `FVS_TENANT_ID`, `FVS_CLIENT_SECRET_ENV`, `FVS_CERTIFICATE_PATH` (with `AZURE_*` fallbacks), plus `FVS_ENV` and `FVS_ENV_FILE`. Typed and validated; a bad value names its variable.
- Per-alias variables `FVS_<ALIAS>_<SETTING>` (TABLE, KEY, TEXT, TITLE, FILTERS, COLUMNS, SEARCHABLE, EVENTHOUSE, DATABASE, INDEX_NAME, INDEX_SUFFIX, CHANGE_COLUMN, DELETE_COLUMN, WHERE, OPTIONS) override the alias file; alias setting `env_prefix`.
- Precedence: defaults < `FVS_*` < `_defaults` < alias < `FVS_<ALIAS>_*` < code arguments.
- `target.index_suffix` for a second index on the same table; `build()` refuses to overwrite an index that belongs to another table, key or text column.
- `FVS_ENV` is saved with each definition, shown by `describe()`, and selects `fvs_aliases.<env>.jsonc` first. `open()` takes identity from the caller's variables, never the saved definition.
- `load_env_file()`, `SearchTable.check_environment()` (flags unrecognised `FVS_` names with "did you mean").
- `samples/aliases/fvs.env.sample`; the sample alias file gains a second-index alias; templates and docs 17 updated; notebook 06 gains `ENV_FILE`; 6 new tests (41 in `tests/test_simple.py`).
### experiments/search-preview 0.6.1a1: commented alias templates (PREVIEW)
- Alias and option files accept JSON with comments (`//`, `/* */`) and trailing commas (`strip_json_comments`); `.jsonc` names are found automatically.
- `samples/aliases/`: `fvs_aliases.sample.jsonc` (worked, commented example), `fvs_aliases.template.minimal.jsonc` (required settings; comments list the defaults) and `fvs_aliases.template.full.jsonc` (every setting at its default with purpose, values and range). Replaces `samples/fvs_aliases.example.json`. Tests check all three parse and validate, and that the full template matches `DEFAULT_OPTIONS`.
- Fix: `CachedReranker` in front of the feature reranker could change scores between pages, because the feature reranker normalises over the window and the cache rescored only the misses. Window-relative rerankers (`context_dependent`) are now cached per whole window. Found by a paging test that failed under some hash seeds.
### experiments/search-preview 0.6.0a1: aliases (PREVIEW)
- `SearchTable(alias="SupportArticles")`: table, columns, Eventhouse, database and options come from an alias file (`aliases_file=`, env `FVS_ALIASES_FILE`, or `fvs_aliases.json` / `search_tables.json` in the working directory or Lakehouse `Files/`). `_defaults` shared by every alias (options deep-merged); `${VAR}` and `${VAR:-default}` expansion; case-insensitive lookup with "did you mean"; unknown settings rejected. Explicit arguments override the alias. An alias with only `table` opens the saved definition.
- `SearchTable.aliases()`, `load_aliases`, `resolve_alias`, `find_alias_file`; `describe()["alias"]`.
- An example alias file, docs 17, notebook 06 (`ALIAS` parameter), 4 new tests (32 in `tests/test_simple.py`).
### experiments/search-preview 0.5.0a1: open an existing SearchTable by name (PREVIEW)
- `SearchTable.open(name, eventhouse=, database=, options=, credential=)`: reconnect with only the source table or index name; table, columns and options come from the definition `build()` saves in the KQL database (registry kind `searchTable`). Session overrides for search, reranker, thresholds, effort, auth and change tracking; `LOCKED_OPTIONS` (embedding, chunking, types, target, metric, source location) raise an error pointing to `build(rebuild=True)`. Unknown names get a "did you mean".
- `SearchTable.list()`, `save()` (persist overrides) and `reindex()` (retrain the e-means clusters from stored vectors; no re-read, no re-embedding).
- Auth settings and credentials are never saved. `refresh()` saves the definition for search tables built with 0.4.0a1; `delete()` removes it.
- Embedding reuse: `SearchIndexer.cache = SearchIndexerCache()` (AI Search name) keeps each chunk's vector keyed by SHA-256 over skill, endpoint, deployment, model, dimensions and exact text, in the KQL table `<index>_embcache`. Rebuilds and resets send only changed text to the model; a model or dimension change re-embeds everything. `SearchTable` turns it on by default (`embedding.reuse_unchanged`), adds `build(reembed=True)` and reports `embeddings_created` / `embeddings_reused`. `reset_indexer(fabric_clear_cache=True)`; `delete(drop_index_table=True)` drops the cache.
- Indexer skills now run once per batch of 50 rows (`fabric_rows_per_batch`), batching cache lookups and embedding calls across rows; identical chunks in a batch are embedded once; a failing batch is retried row by row to isolate per-document errors.
- 14 new tests in `tests/test_simple.py` (28 total); docs 12, 13 and 17, the sample and notebook 06 (modes build / refresh / reindex / search) updated.
### experiments/search-preview 0.4.0a1: SearchTable, the simple layer (PREVIEW)
- `fabric_vecsearch.preview.simple.SearchTable(table, key=, text=, title=, filters=, columns=, searchable=, eventhouse=, database=, options=)`:
  - `build()`, `refresh()`, `search()` / `search_iter()`, `describe()` and `delete()`.
  - Generates the index, data source, skillset (chunking + embeddings), indexer and vector-index names and definitions from the table and columns, and maps results back to the original column names.
  - Trains and maintains the e-means index when Spark is available.
- `DEFAULT_OPTIONS`: every option with typical defaults. Overrides come as a JSON string, dict or `.json` file, are validated, and unknown keys get a "did you mean" hint. Auth modes: notebook, managed identity, service principal (secret read from a named env var or a certificate) and default.
- Chunked tables return one hit per source row by default (`search.collapse`).
- Fix: `LocalEngine` filtered vector search when the key field is not named `id`.
- Docs 17, `notebooks/06_simple_search_table.ipynb`, `samples/simple_search_table.py`, and 14 tests in `tests/test_simple.py`.
### experiments/search-preview 0.3.1a1: dedicated rerankers (PREVIEW)
- New in-process rerankers for `query_type="semantic"`, replacing the LLM judge's network call:
  - `FeatureReranker`: a logistic model over coverage, BM25, phrase, proximity, position, density and retrieval-score features, trainable with `fit()`.
  - `OnnxCrossEncoder`: an int8 ONNX cross-encoder on CPU, with `quantize_cross_encoder()`.
  - `CascadeReranker`: shrinking windows with early exit.
  - `CachedReranker`: an LRU + TTL score cache.
  - `best_window()`: query-aware passage trimming.
- `FabricRerankerParameters` gains the kinds `feature`, `onnxCrossEncoder` and `cascade`, and the options `cache_size`, `parallel_requests` (concurrent LLM / web API calls) and `passage_words`. Rerankers are built once per configuration and reused.
- Semantic queries now retrieve `max(skip + top, window)` results before reranking (AI Search parity). `get_debug_info()` reports `rerank_stages`.
- Docs 16, the sample `sdk_fast_rerank.py`, 21 tests in `tests/test_rerank.py`, and the `rerank` extra (onnxruntime, tokenizers).
### experiments/search-preview 0.3.0a1: tiers 2, 3 and 4 (PREVIEW)
- **Tier 2, relevance, index and ingestion:**
  - Facets: value, numeric and date intervals, ranges, collections and complex sub-fields, in the same KQL request as the search.
  - Highlights and scoring profiles: text weights inside BM25; freshness, magnitude, distance and tag functions with four interpolations and five aggregations.
  - The full Lucene query syntax (fields, boolean operators, phrases with slop, fuzzy, wildcard, regex, boosts); simple-syntax operators; `search.ismatch` inside filters.
  - Analyzers: built-in, language and custom, stored in hidden analyzed columns. Solr synonym maps expanded at query time. `analyze_text` runs the real analyzers.
  - Suggesters, `suggest` and `autocomplete` (oneTerm, twoTerms, oneTermWithContext, fuzzy).
  - int8 scalar and binary quantization, truncation dimension, oversampling, rescoring and discardOriginals.
  - Per-query `filter_override`. Complex fields: paths, `any` / `all` lambdas, geo functions, searchable sub-fields and sub-field select. Semantic captions.
  - SDK indexer pipeline: OneLake / ADLS / Blob / Lakehouse Delta / Eventhouse / inline sources; text, html, docx, pptx and pdf extraction and the parsing modes; field-mapping functions; split, embedding, web API, shaper, merge and conditional skills; index projections with stale-chunk cleanup; high-water-mark and soft-delete tracking; status history.
- **Tier 3, agentic and multimodal:**
  - Extractive or LLM-extracted semantic answers, generative query rewrites fused with RRF, and a lexicon speller.
  - Image queries through AI Vision, Foundry (AML) and web API vectorizers.
  - Knowledge bases: low / medium reasoning effort (LLM planning plus a follow-up round), answer synthesis with `[ref_id:N]` citations, `retrieve_stream`, and SharePoint (Graph search as the user), web (callable) and indexed OneLake / Blob sources (generated pipelines).
  - MCP endpoint (`/knowledgebases/{name}/mcp`) and a REST retrieve endpoint on the reference server.
- **Tier 4, security:**
  - Document-level permission trimming (userIds / groupIds / rbacScope) from Microsoft Graph identities resolved with OBO. Deny by default, an elevated-read opt-in, and re-trimming of continuation tokens and `get_document`.
  - Eventhouse row-level security helper. Sensitivity-label policy trimming.
  - Client-side AES-256-GCM encryption of retrievable-only fields with a Key Vault-wrapped data key, plus key rotation.
- **Reference server:** returns facets, answers, captions and highlights; serves suggest and autocomplete; caches windows per identity.
- **Packaging and tests:** new extras `crypto`, `pdf`, `delta` and `all`. 29 new tests (`tests/test_sdk_tiers.py`); docs 12 (regenerated), 13, 14 and 15; four new samples; CI runs the tier tests and samples.

### experiments/search-preview 0.2.0a1: client SDK (PREVIEW)
- New `fabric_vecsearch.preview.documents`, a client SDK with the names of `azure.search.documents`:
  - `SearchClient` with search, documents, batches and the buffered sender.
  - `SearchIndexClient` and `SearchIndexerClient` (indexers run Fabric notebook or pipeline jobs).
  - The `.models` and `.indexes.models` modules, async clients in `.aio`, and `KnowledgeBaseRetrievalClient` in `.knowledgebases` (minimal effort, extractive data).
- Engines:
  - Eventhouse direct: one KQL round trip per search, with the vector sent as a query parameter. Page lookups, stale-version retry, and streaming-ingestion uploads with client-side cosine normalisation.
  - AI-Search-shaped REST endpoint, with a reference WSGI server for Lakehouse hosting.
  - Local engine.
- Auth: managed identity, service principal and `DefaultAzureCredential` via azure-identity; a per-scope token cache; OBO through `query_source_authorization`, so queries run as the user and Eventhouse RLS applies.
- Tier 2, 3 and 4 features are accepted in the signatures and raise `PreviewFeatureNotAvailable(feature, tier)` (registry in `_stubs.py`, docs/12).
- The preview package now imports lazily, so the SDK loads without pandas or NumPy (standard library only).
- 29 SDK tests; docs 08 to 12; samples; `tools/latency_model.py` (latency estimates calibrated on the published ADX benchmark) and `tools/latency_bench.py` (live measurement).

### experiments/search-preview (new, PREVIEW: fabric-vecsearch-preview 0.1.0a1)
- New package `fabric_vecsearch.preview`: Tier 1 query features for parity with Azure AI Search / Foundry IQ, layered on the existing index.
  - Metadata filters: OData subset or `field()` builder, compiled to pandas / Spark SQL / KQL with an allow-list and escaping.
  - Filter modes preFilter / postFilter / strictPostFilter; the preFilter planner uses an exact path for small or selective sets and boosts nprobe by 1/sqrt(selectivity) (capped), with admin `FilterTuning` thresholds.
  - Similarity and final-score thresholds, top / skip / select / include_total_count, and debug timings.
  - Hybrid BM25 + vector search with weighted RRF (k=60), multi-vector queries, a Lakehouse keyword index (build / refresh), and Eventhouse BM25 at query time.
  - Query vectorizers (Azure OpenAI / Foundry, callable) with a guard against mismatched models; rerankers (LLM 0-4, cross-encoder, callable) over the top 50.
  - Validation: `filtered_recall` and `relevance_report`.
- 25 tests, 5 Fabric notebooks, 7 docs pages, and the `.github/workflows/search-preview.yml` workflow.

### experiments/performance (new, experimental: fvx_perf 0.1.0)
* Rust workspace (`fvx-core` kernels, `fvx-py` PyO3 bindings): L2 normalise, Matryoshka truncation, fused
  nearest-centroid assignment, per-cluster sums, bfloat16 / float16 / int8 / binary codecs, range scoring.
  NumPy reference implementation of every kernel with parity tests; NumPy fallback when the module is absent.
* `FastLakehouseStore`: Lakehouse store for Fabric Python notebooks without Spark (DuckDB reads, delta-rs writes,
  MERGE, DELETE, CDF), plug-compatible with `VectorIndexManager`; index written sorted by cluster_id in one commit;
  compressed storage with rescoring; in-memory compressed IVF search; preflight checks.
* `fvx_perf.accelerate()` swaps Rust kernels into `fabric_vecindex` (any store).
* Six Fabric Python notebooks (00 setup check + 01-05 mirroring the root notebooks), benchmarks, 8 docs,
  GitHub workflow `.github/workflows/perf-native.yml` (Rust checks, cargo-deny, tests on 3.10-3.13, manylinux wheels,
  release with checksums + provenance, optional OIDC deploy to OneLake) and Dependabot.
* Not yet verified: Rust compilation (done by CI), runs on Fabric.

### fabric_vecindex
* Effort presets: `build_effort` and `search_effort` (`fast` | `balanced` | `accurate`), like AI Search
  efConstruction / efSearch; per-query `search(..., effort=...)`. `balanced` equals the previous defaults.
* Warm-start re-index: training starts from the previous centroids (3 passes instead of 5) when they
  still fit the data (`warm_start_max_mse_ratio`, default 2.0); otherwise trains cold.
* Built-in e-means trainer: per-cluster sums now use sort + reduceat instead of an unbuffered scatter-add.
  Training is 3.2x faster (100k x 384, 512 lists: 29.4 s to 9.3 s) with identical results.

## 0.1.0 (2026-12-20)
* First pre-release: e-means IVF index for Eventhouse and Lakehouse; full, partial and auto re-index;
  admin re-index policy; validation suite; five Fabric notebooks; KQL templates; docs.
* Verified offline (unit tests and synthetic benchmarks). Live Fabric verification remains open.
