# SDK reference

This page describes the supported public SDK surface. Only public names listed in each package's `__all__` are part
of the supported API. Underscore-prefixed modules and helpers are internal.

## Client classes

| Import | Use |
|---|---|
| `fabric_search.SearchClient` | Search an Eventhouse index, use an in-process index with `from_documents`, and add or delete documents. |
| `fabric_search.indexes.SearchIndexClient` | Create and manage indexes, build documents, and manage security and knowledge-base resources. |
| `fabric_search.knowledgebases.KnowledgeBaseClient` | Retrieve passages or cited answers for an agent. |
| `fabric_search.aio.SearchClient` | Async twin of `SearchClient`; network operations run off the event loop. |
| `fabric_search.aio.SearchIndexClient` | Async twin of `SearchIndexClient`. |
| `fabric_search.aio.KnowledgeBaseClient` | Async twin of `KnowledgeBaseClient`. |

## `SearchClient`

Constructor: `SearchClient(endpoint, index_name, credential=None, *, database=None, ...)`. Set an explicit
`database` for Eventhouse. Credentials can come from `azure-identity` or `fabric_search.identity`.

| Method or property | Purpose |
|---|---|
| `from_documents(index, documents=(), ...)` | Create an in-process client for tests, demos and small datasets. |
| `from_alias(alias, ...)` | Resolve a named index and connection from an alias file and environment. |
| `search(search_text=None, **kwargs)` | Keyword, vector or hybrid search; returns lazy `SearchItemPaged`. |
| `suggest(text, suggester_name, ...)` | Return matching documents from a configured suggester. |
| `autocomplete(text, suggester_name, ...)` | Return term completions from a configured suggester. |
| `get_document(key, selected_fields=None, ...)` | Read one document by key. |
| `get_document_count(...)` | Count documents. |
| `upload_documents(documents, new_keys_only=...)` | Append new documents. Eventhouse does not support atomic replacement. |
| `delete_documents(documents)` | Delete or hide documents by key, subject to the backend's semantics. |
| `merge_documents(...)`, `merge_or_upload_documents(...)` | Merge operations are not supported for Eventhouse documents; use a full build for replacements. |
| `index_name` | Name of the index associated with this client. |
| `close()` | Close the client's HTTP resources; also supports `with`. |

### `SearchItemPaged`

| Member | Purpose |
|---|---|
| Iteration | Retrieve results lazily; no query runs until iteration or a result method is called. |
| `by_page(continuation_token=None)` | Iterate result pages. Protected reads cannot be resumed with a token. |
| `continuation_token` | Token to resume an unprotected paged result with the same client. |
| `get_count()` | Total count where the selected query supports it. |
| `get_facets()` | Facet buckets requested for the search. |
| `get_answers()` | Extractive or model-selected answers when configured. |
| `get_debug_info()` | Stage timings, index versions, and KQL when debug output is enabled. |

## `SearchIndexClient`

| Method | Purpose |
|---|---|
| `create_index(index)` | Create an index definition. |
| `create_or_update_index(index, allow_index_downtime=False)` | Save an index definition; incompatible stored documents require an explicit downtime allowance and rebuild. |
| `create_index_from_table(table, key, text, ...)` | Derive an index definition from an existing source table and options. |
| `create_index_from_alias(alias, ...)` | Create an index from an alias entry. |
| `build_index(index_name, ...)` | Read, transform, embed and publish a complete replacement index. |
| `begin_build_index(index_name, workspace_id, item_id, ...)` | Start a Fabric notebook job that builds the index; returns `IndexBuildPoller`. |
| `get_index`, `list_indexes`, `list_index_names`, `delete_index` | Read, enumerate or remove index definitions. Deleting a definition does not drop its data tables. |
| `get_index_statistics(index_name)` | Read document/index statistics. |
| `get_index_status(index_name)` | Get current build and vector-index status. |
| `get_search_client(index_name, **kwargs)` | Create a `SearchClient` using this client's connection. |
| `get_vector_index_manager(index_name, ...)` | Get a vector-index manager for approximate search and upkeep. |
| `analyze_text(index_name, text, ...)` | Inspect the terms produced by an analyzer. |
| `create_synonym_map`, `create_or_update_synonym_map`, `get_synonym_map`, `list_synonym_maps`, `delete_synonym_map` | Manage synonym maps. |
| `set_sensitivity_labels`, `list_sensitivity_labels` | Manage labels used in permission trimming. |
| `enable_row_level_security`, `disable_row_level_security` | Configure Eventhouse row-level security for an index. |
| `rotate_data_key`, `rotate_encryption_key` | Rotate client-side encryption keys; see the security guide before use. |
| `create_or_update_knowledge_source`, `get_knowledge_source`, `list_knowledge_sources`, `delete_knowledge_source` | Manage knowledge-base sources. |
| `create_or_update_knowledge_base`, `get_knowledge_base`, `list_knowledge_bases`, `delete_knowledge_base` | Manage knowledge-base definitions. |
| `from_environment(...)`, `from_alias(...)` | Construct a client from environment settings or an alias file. |
| `close()` | Close network resources; also supports `with`. |

`IndexBuildPoller` exposes `status()`, `done()`, `wait(timeout=...)` and `result(timeout=...)`.

## Async clients and results

The async package mirrors the corresponding synchronous client methods as coroutines or async iterators. It uses
worker threads for the blocking network calls; it does not change server-side query latency.

| Public member | Purpose |
|---|---|
| `aio.SearchClient.index_name` | The associated index name. |
| `aio.SearchClient.search(...)` | Async wrapper returning `AsyncSearchItemPaged`. |
| `AsyncSearchItemPaged` | Async iteration, `by_page()`, `get_count()`, `get_facets()`, `get_answers()`, `get_debug_info()` and `continuation_token`. |
| `aio.SearchIndexClient` | Async equivalents of `SearchIndexClient`; `list_indexes` and `list_index_names` are async iterators. |
| `aio.SearchIndexClient.get_search_client(...)` | Create an async search client with the existing connection. |
| `aio.SearchIndexClient.begin_build_index(...)` | Begin a Fabric build job and return async `IndexBuildPoller`. |
| `aio.IndexBuildPoller.job_id` | Fabric job identifier; the poller's status, wait and result methods are async. |
| `aio.KnowledgeBaseClient` | Async `retrieve` and streaming `retrieve_stream`. |

## Search and definition models

Public model imports are under `fabric_search.indexes`. These model objects validate and serialize index definitions.

| Model names | What they configure |
|---|---|
| `SearchIndex`, `SearchField`, `SimpleField`, `SearchableField`, `VectorField`, `ComplexField`, `SearchFieldDataType` | Index and field schema: key, text, vector, filterable, sortable, facetable, nested and permission fields. |
| `VectorSearchProfile`, `AzureOpenAIVectorizer`, `AIVisionVectorizer`, `AzureMLVectorizer`, `WebApiVectorizer`, `VectorCompression` | Vector metric, query embedding, image embedding, and compressed storage. |
| `SemanticConfiguration`, `RerankerOptions`, `ScoringFunction`, `ScoringProfile` | Semantic fields, reranking stages and score boosts. |
| `AnalysisComponent`, `CustomAnalyzer`, `SearchSuggester`, `SynonymMap` | Text analysis and query suggestions. |
| `DataSource`, `FieldMapping`, `SearchDefaults`, `SplitSkill`, `AzureOpenAIEmbeddingSkill`, `WebApiSkill`, `PythonSkill`, `skill` | Ingestion source, field mapping, default search behavior, splitting and custom skills. |
| `EncryptionKey`, `SensitivityLabel` | Client-side encryption and sensitivity-label access. |

Other public query/results names include `VectorQuery`, `odata`, `IndexingResult`, `IndexBuildResult`, `IndexStatistics`,
`AnalyzedToken`, `QueryAnswerResult` and `QueryCaptionResult`.

The top-level package also exports `check_environment`, `load_env_file`, `SearchItemPaged`, `__version__`, and the
public exceptions `HttpResponseError`, `ResourceNotFoundError`, `ResourceExistsError`, `ClientAuthenticationError`,
`ServiceRequestError`, `RequestEntityTooLargeError` and `FeatureNotSupportedError`.

### Public model properties and helpers

`SearchField` exposes `is_vector`. `SearchIndex` exposes `key_field`, `table`, `field(name)`, `vector_fields()`,
`searchable_fields()`, `scoring_profile(name)`, `suggester(name)`, `permission_fields()`, `vector_profile(field)`,
`semantic_configuration(name=None)`, `to_json()` and `from_json(data)`. Model constructors accept named settings
documented in the [index guide](02-indexes-and-ingestion.md) and [configuration reference](09-configuration.md).

## Knowledge bases

| Name | Purpose |
|---|---|
| `KnowledgeBase`, `KnowledgeSource`, `AzureOpenAIChatModel` | Declare retrieval sources, model and response mode. |
| `KnowledgeBaseClient.retrieve(question, ...)` | Plan searches if configured, gather passages and optionally produce a cited answer. |
| `KnowledgeBaseClient.retrieve_stream(question, ...)` | Yield references and answer text as events. |
| `KnowledgeBaseClient.close()` | Close its worker pool and network resources; also supports `with`. |
| `RetrievalResult`, `RetrievalReference` | Retrieval text, references and per-step activity. |

## Identity helpers

Use `fabric_search.identity` to construct credentials and approve outbound hosts. `trust_kusto_hosts(*hosts)` and
`trust_cognitive_hosts(*hosts)` are operator-controlled approvals; do not derive them from user input or environment
variables.

The public names include `managed_identity`, `service_principal`, `default_credential`, `OnBehalfOf`,
`StaticTokenCredential`, `CallableTokenCredential`, `FabricNotebookCredential`, `AzureKeyCredential`, `AccessToken`,
`TokenCache`, `check_kusto_endpoint`, `check_cognitive_endpoint`, `cognitive_headers`,
`trust_cognitive_hosts` and `trust_kusto_hosts`. Scope constants are `KUSTO_SCOPE`, `FABRIC_API_SCOPE` and
`COGNITIVE_SERVICES_SCOPE`. Optional `azure-identity` is imported when a credential helper needs it.

## `fabric_search.indexing`

The complete public name set is `IndexConfig`, `ReindexPolicy`, `IndexState`, `HealthReport`, `ReindexDecision`,
`VectorIndexManager`, `EventhouseStore`, `SparkLakehouseStore`, `DeltaLakehouseStore`, `DeltaStoreConfig`,
`tables_uri`, `IndexBusyError`, `validation`, `exact_search`, `recall_at_k`, `autotune_nprobe`, `filtered_recall`,
`relevance_report`, `ranking_metrics`, `SparkEngine` and `KeywordIndex`. The package exports only the names in
`fabric_search.indexing.__all__`; kernels, codecs, KQL builders and table I/O are internal.

Common manager methods are `full_index()`, `incremental_index()`, `maintain()`, `search()`, `search_exact()`,
`delete_ids()` and `validate()`. `IndexConfig` controls index construction; `ReindexPolicy` controls when maintenance
rebuilds or raises the probe count. See [Lakehouse](10-lakehouse.md), [thresholds](../05-reindex-policy-and-thresholds.md)
and [effort presets](../08-effort-presets-and-warm-start.md).

## `fabric_search.rerankers`

Public reranker names are `Reranker`, `FeatureReranker`, `OnnxCrossEncoder`, `CascadeReranker`, `CachedReranker`,
`best_window` and `quantize_cross_encoder`. Use these directly with a `SearchClient` override or configure a
`RerankerOptions` model on a semantic configuration.

## Alias options and environment variables

The full configuration reference is [Configuration](09-configuration.md). Its option groups are:

| Group | Controls |
|---|---|
| `source` | Table/source kind, location, deletion marker and optional Eventhouse predicate. |
| `target` | Eventhouse, database and index naming. |
| `embedding` | Endpoint, deployment, model, dimensions and unchanged-text reuse. |
| `chunking` | Whether text is split and the chunk size/overlap. |
| `vector` | Metric, build/search effort and candidate count. |
| `search` | Default mode, result count, semantic reranking, fields and chunk grouping. |
| `reranker` | Feature, ONNX, chat or Web API reranker and its model settings. |
| `auth` | Credential mode and identity details. Secrets are referenced by environment-variable name, never stored in options. |
| `types` | Per-column EDM type overrides. |

| Environment variable | Maps to / purpose |
|---|---|
| `FVS_EVENTHOUSE`, `FVS_DATABASE` | Eventhouse query endpoint and KQL database used by index/search clients. |
| `FVS_INDEX_SUFFIX` | Add a suffix when deriving the target index name. |
| `FVS_WORKSPACE`, `FVS_LAKEHOUSE` | Default source workspace and Lakehouse for indexing. |
| `FVS_AOAI_ENDPOINT` | Default embedding endpoint; also the default chat-reranker endpoint unless overridden. |
| `FVS_EMBEDDING_DEPLOYMENT`, `FVS_EMBEDDING_MODEL`, `FVS_EMBEDDING_DIMENSIONS` | Model and vector dimensions used while embedding source text and query text. |
| `FVS_BUILD_EFFORT`, `FVS_SEARCH_EFFORT` | Vector index training effort and default search probe effort. |
| `FVS_RERANKER_KIND`, `FVS_RERANKER_DEPLOYMENT`, `FVS_RERANKER_ENDPOINT`, `FVS_RERANKER_MODEL_PATH`, `FVS_RERANKER_TOKENIZER_PATH`, `FVS_RERANKER_URL` | Select and configure the optional reranker for search results. |
| `FVS_AUTH_MODE`, `FVS_CLIENT_ID`, `FVS_TENANT_ID`, `FVS_CLIENT_SECRET_ENV`, `FVS_CERTIFICATE_PATH` | Credential strategy and identity configuration. The secret variable contains a **name**, not a secret value. |
| `FVS_ENV` | Select the environment-specific alias filename. |
| `FVS_ENV_FILE` | Load an approved `.env` file; unsafe names and secret values are rejected. |
| `FVS_ALIASES_FILE` | Explicit alias file path. |
| `FVS_<ALIAS>_<SETTING>` | Override one alias, for example `FVS_SUPPORT_ARTICLES_TABLE` or `FVS_SUPPORT_ARTICLES_OPTIONS`. |
| `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_CLIENT_CERTIFICATE_PATH` | Azure Identity fallbacks used only when their corresponding `FVS_*` setting is unset. |

These are defaults, not user identity or host-trust controls. Arguments in code override alias/environment options;
the exact precedence and each option's accepted values are in [Configuration](09-configuration.md).

The SDK also recognizes Azure Identity fallbacks such as `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and
`AZURE_CLIENT_CERTIFICATE_PATH`. Do not put credentials, host approvals, or untrusted routing settings in shared
configuration files. `load_env_file()` only accepts the safe names documented in [Configuration](09-configuration.md).
