# 13. Migration to `fabric-search` 1.0

Version 1.0 replaces three packages. The old import paths are gone and there are no compatibility imports.

| Before | Now |
|---|---|
| `fabric-vecindex` (`fabric_vecindex`) | `fabric_search.indexing` |
| `fabric-vecsearch-preview` (`fabric_vecsearch.preview`) | `fabric_search` |
| `fvx-perf` (`fvx_perf`) | `fabric_search.indexing`: `FastLakehouseStore` is now `DeltaLakehouseStore`. The Rust kernels are gone; NumPy does their work |

## What happens to existing data

Nothing needs to be rebuilt.

- Table names, KQL functions, hidden columns, the registry table `FvsRegistry` and the format of encrypted values are
  unchanged.
- Index definitions, synonym maps, labels, knowledge sources and knowledge bases saved by earlier versions are read, and
  written in the new form when you save them. Earlier versions cannot read the new form: upgrade the apps that read an
  index before the job that updates its definition.
- Data sources, skillsets and indexers were separate objects. They are not converted. Add a `DataSource` to the index,
  save it with `create_or_update_index`, and run `build_index`.
- `build_index` does not replace a table that an earlier version filled. Copy the definition to an index with a new name,
  build that, and point your apps to it.

## Clients and models

| Before | Now |
|---|---|
| `fabric_vecsearch.preview.documents.SearchClient` | `fabric_search.SearchClient` |
| `documents.indexes.SearchIndexClient` | `fabric_search.indexes.SearchIndexClient` |
| `SearchIndexerClient`, `SearchIndexer`, `SearchIndexerSkillset`, `SearchIndexerDataSourceConnection` | `DataSource` on the index, and `SearchIndexClient.build_index` |
| `KnowledgeBaseRetrievalClient`, request and message objects | `KnowledgeBaseClient.retrieve(question)` |
| `SearchTable(...)`, `SearchTable.open(...)` | `SearchIndexClient.create_index_from_table`, `SearchClient(endpoint, name)` |
| `SearchTable(alias=...)` | `SearchClient.from_alias`, `SearchIndexClient.from_alias` |
| `SearchTable.build()`, `.refresh()` | `SearchIndexClient.build_index` |
| `documents.credentials` | `fabric_search.identity` |
| `VectorizedQuery(vector=...)`, `VectorizableTextQuery(text=...)`, `VectorizableImageUrlQuery(url=...)`, `VectorizableImageBinaryQuery(base64_image=...)` | `VectorQuery(vector=)`, `(text=)`, `(image_url=)`, `(image_base64=)` |
| `VectorSearch(profiles, algorithms, vectorizers, compressions)`, `HnswAlgorithmConfiguration` | `SearchIndex(vector_profiles=[VectorSearchProfile(...)])` |
| `ExhaustiveKnnAlgorithmConfiguration` | `VectorSearchProfile(exhaustive=True)` |
| `ScalarQuantizationCompression`, `BinaryQuantizationCompression`, `RescoringOptions` | `VectorCompression(kind="scalar" or "binary", ...)` |
| `AzureOpenAIVectorizerParameters(resource_url, deployment_name, model_name)` | `AzureOpenAIVectorizer(endpoint, deployment, model)` |
| `SemanticSearch`, `SemanticPrioritizedFields`, `SemanticField` | `SemanticConfiguration(title_field="...", content_fields=["..."])` |
| `FabricRerankerParameters` | `RerankerOptions` |
| `FreshnessScoringFunction` and the other three, `TextWeights` | `ScoringFunction(kind=...)`, `ScoringProfile(text_weights={...})` |
| `SearchResourceEncryptionKey(vault_uri=)` | `EncryptionKey(vault_url=)` |
| `FabricSensitivityLabel` | `SensitivityLabel` |
| Shaper, Merge and Conditional skills, index projections | a `@skill` function; `SplitSkill` with `parent_key_field` |

## Arguments

| Before | Now |
|---|---|
| `query_source_authorization=<token of the user for your API>` | `user_assertion=` |
| – | `user_token=` (an Eventhouse token), `user_id=` (agent mode) |
| `x_ms_enable_elevated_read=True`, `fabric_allow_elevated_read=True` | `elevated_read=True`, `allow_elevated_read=True` |
| `hybrid_search=HybridSearch(max_text_recall_size=, count_and_facet_mode=)` | `max_text_recall=`, `count_and_facet_mode=` |
| `filter_override=`, `threshold=VectorSimilarityThreshold(...)`, `SearchScoreThreshold(...)` | `VectorQuery(filter=, min_similarity=, min_score=)` |
| `upload_documents(docs, fabric_assume_new=True)` | `upload_documents(docs, new_keys_only=True)` |
| other `fabric_` arguments | the same name without the prefix |
| `permission_filter_option="enabled"` | not needed: permission fields always apply |
| option `search.collapse` | `search.group_chunks` |
| options `index.*` | `ReindexPolicy` and `build_index(train=...)` |
| option `source.change_column` | removed: every build reads the source |
| `FABRIC_VECSEARCH_ENABLE_PREVIEW` | removed: nothing is behind a switch |

## Removed

| Removed | Why, and what to use |
|---|---|
| Connections to a real Azure AI Search service | use `azure-search-documents` |
| `SearchApp` HTTP server, endpoint mode, MCP endpoint | the clients talk to the Eventhouse. For an HTTP or MCP interface, call the client from your own web app |
| `SearchIndexingBufferedSender`, `IndexDocumentsBatch` | `upload_documents` with a list |
| `get_service_statistics` | – |
| The first preview's `SearchClient(backend, profile)`, `SearchProfile` and `field(...)` | `odata()` for safe filter values, and the client with `SparkEngine` for a Lakehouse, or an Eventhouse |
| `FVS_ENV` check when building | `FVS_ENV` now only selects the alias file. Use another database or `index_suffix` per environment |

## Changed behaviour

- A user argument without a value is an error. Before, `query_source_authorization=None` searched without a user.
- `build_index` replaces all documents at once. Documents that were only added with `upload_documents` are gone after a
  build.
- With row-level security, users can no longer read the vector index tables, and sensitivity labels and groups are
  enforced by the Eventhouse too. Run `enable_row_level_security` again after the upgrade.
