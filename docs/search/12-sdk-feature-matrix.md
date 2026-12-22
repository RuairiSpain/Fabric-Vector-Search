# 12. SDK feature matrix

The Fabric alpha SDK has two runtime profiles. **Supported** means the conservative SDK default,
not Azure AI Search parity, a managed Fabric capability, GA or live validation. `PREVIEW_FEATURE_TIERS`
continues to describe implementation history; a tier number does not describe runtime availability.
`SDK_FEATURE_AVAILABILITY` classifies those feature families (`supported`, `opt-in`, `unavailable`);
`SDK_FEATURE_AVAILABILITY_BY_BACKEND[backend]` supplies backend-specific execution overrides.
For `sdk_indexer_pipeline`, `data_sources` and `skillsets` execution, `local` is `opt-in` and
`eventhouse` and `hosted` are `unavailable`; storing metadata is separate. Neither export discovers
a remote service's capabilities.

```sh
export FABRIC_VECSEARCH_ENABLE_PREVIEW=1  # enable implemented experimental operations
# To restore the default:
unset FABRIC_VECSEARCH_ENABLE_PREVIEW
```

Set this in the operator's process before constructing a client or reference `SearchApp`; recreate
the client or restart the app after changing it. Only exact `1` enables preview: empty, `0`, `false`,
`true`, whitespace and all other values give the supported profile. Neither constructors, request
keywords, HTTP headers/bodies, `.env` files nor aliases can override it. Async wrappers, SDK-created
children and lazy pagers keep the captured setting. A user-supplied client factory or hosted service
is independently configured. The SDK does not transmit its profile; the reference server checks its
own profile after resource authorization. Third-party services own their hidden index defaults,
opaque continuation state and response metadata; the SDK gates the request options it can see.
Hosted filter strings remain service-owned; the SDK inspects explicit `search.ismatch` and
`search.ismatchscoring` calls for full syntax without enforcing the direct filter grammar.
On supported-only clients the query-type argument, when supplied, must be a literal. The
reference server still performs its own schema and backend/profile checks.

| Feature at execution | Default | With `=1` and backend prerequisites |
|---|---|---|
| Browse, simple text, raw vectors and hybrid; checked filters, effort, thresholds, order, projection, counts and paging | Supported where implemented | Same |
| Ordinary suggest/autocomplete, facets/highlights; analyzers, synonyms and compression on an existing compatible index | Supported where implemented | Same |
| Index/registry metadata and unconditional non-destructive administration, Fabric job indexers, raw document writes | Supported where implemented. Local/compatible hosted writes; direct Eventhouse delete and caller-certified fresh-key append only. | Same |
| Semantic reranking (including a default semantic configuration and fast rerankers), captions/answers, full syntax including search filter predicates, lexicon spelling, generative rewrites, and explicit/default scoring profiles | Opt-in required | Local/direct with compatible fields, models and query policies; hosted forwarding only if the service supports the operation. Lexicon spelling is still refused on protected reads; suggestion/autocomplete filters on the reference engines do not execute text predicates. |
| Query-time text/image vectorization, including wrapper defaults | Opt-in required | A compatible vectorizer or trusted override. Destination, identity and field checks still apply. |
| Knowledge-base retrieval, planning, synthesis, streaming and reference-server MCP; generating ingestion definitions for an indexed knowledge source | Opt-in required | Configured source, identity and model requirements still apply. Local-only pipeline target rules also apply to running generated indexers. Plain metadata operations do not execute retrieval. |
| SDK indexer run/reset, including ingestion without a skillset, configured skills, and `SearchTable.build()`/`refresh()` | Opt-in required | In-process `LocalEngine` targets only, with checkpoint/projection checks and existing serialization requirements. Fabric job run/reset/status do not require opt-in. A cache reset switches to a new generation and does not drop physical tables or fall back to older entries. |
| Permission trimming, RLS, label policy, ciphertext reads, authorized rewrap and add-only key maintenance | Always enforced where applicable | Same; this flag does not substitute for a credential, guard or operator approval. |
| Direct Eventhouse replacement/merge, SDK pipeline writes, keyword refresh/rebuild over existing rows, and conditional admin without atomic compare/apply; unbound ordered suggestions in the reference server; table drops from SDK delete, DEK rewrite/retirement or unimplemented skills | Unavailable where restricted | Still unavailable; no opt-in hint. |

On a supported client, experimental calls raise `PreviewFeatureNotAvailable` (`.feature`, `.tier`)
without automatic fallback. The reference server returns HTTP 501 `FeatureNotAvailable` for its
profile/feature refusals. Syntax, schema, policy and backend errors keep their normal contracts.

**Migrating existing callers:** Keep simple text and supply already-computed vectors with
`VectorizedQuery(vector=query_embedding, fields="contentVector")`. Or opt in before construction to
keep query-time embedding, semantic options, `query_type="full"`, rewrites or scoring profiles.
If a stored index has `default_scoring_profile`, remove that default for supported-only searches;
the SDK does not silently ignore it. On an existing `SearchTable`, use `mode="keyword", semantic=False`
or use `.client.search()` with a supplied vector. For direct Eventhouse bulk replacement or ingestion,
use a separately managed workflow with the required storage guarantees, not the environment flag.
Direct continuation tokens now resume only on the issuing client; discard older tokens and restart
from a fresh search. Protected direct reads still do not issue resume tokens.

## Tier 1 (0.2.0a1): implemented or mapped

| Area | Feature | State |
|---|---|---|
| Query | `search_text` with BM25 (k1 1.2, b 0.75), `search_fields`, `search_mode` any/all | Implemented |
| Query | `VectorizedQuery`, several vector queries and several `fields` | Supported |
| Query | `VectorizableTextQuery` | Opt-in, compatible encoder required |
| Query | Hybrid (text + vectors) with weighted RRF (k=60), `HybridSearch.max_text_recall_size` | Implemented |
| Query | `filter` (OData subset: eq ne gt ge lt le, and/or/not, `search.in`, datetimes) | Implemented |
| Query | `vector_filter_mode` preFilter / postFilter / strictPostFilter, with an adaptive preFilter planner | Implemented |
| Query | `VectorSimilarityThreshold`, `SearchScoreThreshold` | Implemented |
| Query | `top`, `skip`, `select`, `include_total_count`, `order_by` | Field ordering requires retrievable sortable scalars; applied before paging to browse matches or a bounded relevance pool |
| Query | `query_type='semantic'`, `semantic_configuration_name`, `semantic_query`, `@search.reranker_score` (0-4) | Opt-in (reranker from `fabric_reranker` or a callable) |
| Query | `exhaustive=True`, and the ExhaustiveKnn algorithm | Implemented (exact scan) |
| Query | `query_source_authorization` | OBO pass-through (Eventhouse RLS applies) plus document-level trimming (tier 4) |
| Query | `debug` | Implemented (`get_debug_info()`) |
| Results | Iteration, `by_page`, continuation tokens, `get_count`, `get_facets`, `get_answers`, `get_debug_info` | Implemented |
| Documents | `upload`, `merge`, `merge_or_upload`, `delete`, `index_documents`, `IndexDocumentsBatch` | Local and compatible HTTP endpoints: supported. Direct Eventhouse: delete and explicit new-key append (`fabric_assume_new=True`) only. |
| Documents | `SearchIndexingBufferedSender` (batch size, timer and callbacks) | Implemented |
| Documents | `get_document`, `get_document_count` | Implemented |
| Index | `create_index`, `create_or_update_index`, `get_index`, `list_indexes`, `list_index_names`, `delete_index` | Implemented |
| Index | `get_index_statistics`, `get_service_statistics`, `analyze_text` (every built-in and custom analyzer) | Implemented |
| Index | `HnswAlgorithmConfiguration` | Mapped to e-means IVF (`ef_search` sets the effort) |
| Index | `AzureOpenAIVectorizer`, `WebApiVectorizer` | Storable configuration; using it to vectorize a query is opt-in |
| Indexers | `create_or_update_indexer`, `run_indexer`, `reset_indexer`, `get_indexer_status` | Fabric jobs by default; SDK pipeline run/reset require opt-in and an in-process target |
| Indexer cache | `SearchIndexer.cache` (`SearchIndexerCache`) | Used by opted-in ingestion; reuses eligible embedding-skill outputs by content hash |
| Agentic | `KnowledgeBaseRetrievalClient.retrieve` / `retrieve_stream` | Opt-in |
| Async | `aio.SearchClient`, `aio.SearchIndexClient`, `aio.SearchIndexerClient` | Implemented (thread offload) |

## Tier 2 - relevance, index and ingestion features (0.3.0a1)

Guide: docs [13](13-sdk-tier2-relevance-and-ingestion.md).

| Feature key | How it works on Fabric |
|---|---|
| `analyzers` | built-in and custom analyzers run in the SDK; analyzed tokens stored in hidden columns. |
| `autocomplete` | oneTerm, twoTerms and oneTermWithContext completions ranked by document frequency. |
| `complex_fields` | dynamic columns; paths and any/all lambdas in filters; searchable sub-fields. |
| `data_sources` | OneLake files, Lakehouse Delta tables, ADLS Gen2, Blob, Eventhouse tables, inline records. |
| `fast_rerankers` | in-process feature, ONNX cross-encoder and cascade rerankers with a score cache; replaces the LLM judge's network call (docs/16). |
| `facets` | value, interval (numeric and date) and range facets; KQL summarize in the same request (batch). |
| `highlight_fields` | client-side fragments from the analyzed query terms; custom pre/post tags. |
| `per_query_filter` | filter_override on each vector query. |
| `query_type=full` | Lucene syntax: fields, boolean operators, phrases with slop, fuzzy, wildcard, regex, boosts. |
| `scoring_parameters` | name-value1,value2 parameters for distance and tag functions. |
| `scoring_profile` | text weights inside BM25; freshness, magnitude, distance and tag functions on the ranked window. |
| `semantic_captions` | extractive captions from the semantic content fields, with highlights. |
| `semantic_reranking` | semantic reranking with a configured model or callable. |
| `skillsets` | split, Azure OpenAI embedding, web API, shaper, merge and conditional skills; index projections. |
| `sdk_indexer_pipeline` | in-process ingestion into eligible LocalEngine targets, with or without skills. |
| `suggest` | documents whose source fields contain words starting with the typed text; fuzzy optional. |
| `suggesters` | prefix matching on the suggester source fields (has_prefix). |
| `synonym_maps` | Solr-format synonym maps in the registry; expanded per field at query time. |
| `truncation_dimension` | Matryoshka truncation of the quantized vectors (originals kept for rescoring). |
| `vector_compression` | int8 scalar and binary quantization with oversampling and full-precision rescoring. |
| `vectorizable_text_query` | embeds supplied query text with a compatible vectorizer or callable. |

## Tier 3 - agentic and multimodal (0.3.0a1)

Guide: docs [14](14-sdk-tier3-agentic-and-multimodal.md).

| Feature key | How it works on Fabric |
|---|---|
| `knowledge_base_answer_synthesis` | answerSynthesis output with [ref_id:N] citations. |
| `knowledge_base_planning` | low / medium reasoning effort: a chat model plans sub-queries (medium adds a follow-up round). |
| `knowledge_base_retrieval` | retrieves data with source references, even at minimal reasoning effort. |
| `knowledge_base_streaming` | retrieve_stream yields activity, references and answer deltas. |
| `knowledge_sources_non_index` | remote SharePoint (Graph search as the user), web (your search callable), indexed OneLake / Blob (generated index, skillset and indexer). |
| `mcp_endpoint` | Model Context Protocol tools/list and tools/call on /knowledgebases/{name}/mcp. |
| `query_rewrites` | generative rewrites from a chat model, fused with RRF across text and vector legs. |
| `query_speller` | lexicon speller over the index vocabulary (edit distance 2). |
| `semantic_answers` | extractive answers; a chat model extracts the span when one is configured. |
| `vectorizable_image_query` | image URL / base64 queries through AI Vision, Foundry (AML) or web API vectorizers. |

## Tier 4 - security and enterprise (0.3.0a1)

Guide: docs [15](15-sdk-tier4-security.md).

| Feature key | How it works on Fabric |
|---|---|
| `encryption_key` | client-side AES-256-GCM for retrievable-only fields; data key wrapped by Key Vault. |
| `permission_filter` | userIds / groupIds (/ rbacScope) trimming from the user's Graph identity; Eventhouse RLS helper. |
| `sensitivity_labels` | label field + label policy (who may read each label) trimming. |

## Unavailable capabilities and configuration requirements

| Key | Tier | Recommended path |
|---|---|---|
| `cognitive_skill` | 2 | built-in Azure AI services skills (OCR, entity recognition, translation...) are not run by the SDK; call them from a WebApiSkill or a Fabric notebook. |
| `rbac_scope` | 4 | rbacScope permission fields need fabric_rbac_scope_resolver= (token -> list of scopes). |

## Behaviour differences you should know about

| Area | Azure AI Search | This SDK on Fabric |
|---|---|---|
| Simple syntax `a -b` with searchMode=any | `a OR NOT b` (matches almost everything) | `-b` always excludes |
| Semantic ranker | Microsoft-hosted model | Your Azure OpenAI chat deployment, a web API, or a callable (`fabric_reranker`) |
| Scoring profile functions | Applied to every match | Applied to a ranked window of 200 (`fabric_scoring_window`); explicit field ordering uses the bounded `max_window` relevance pool |
| Per-leg recall | Service limits apply | Integer vector `k` 1–1,000; integer text recall 1–10,000; derived vector candidate cut at most 50,000, independently of page size and the final window |
| Keyword-only rewrites | Service ranking | Count and facets use the unique authorized matches of the original and all rewrites, even past the candidate cut |
| Eventhouse IVF compatibility | — | Indexed retrieval checks generation dimension/metric and requires confirmed state and source revisions. A mismatch does not block notebook keyword-only or explicit exhaustive queries. Frozen core `0.2.1` still supports direct browse with current-row checks. |
| Facets on vector / hybrid queries | k nearest + text matches (countAllResults) | The same two modes via `HybridSearch.count_and_facet_mode` |
| Fuzzy `term~2` in Eventhouse | Edit distance 2 | Edit distance 1 in KQL (RE2 alternation); distance 2 in the local engine |
| Customer-managed keys | Whole index encrypted by the service | Retrievable-only fields encrypted client-side; the rest relies on OneLake / Eventhouse encryption |
| Permission trimming | Service resolves the token | SDK resolves the user and groups with Microsoft Graph (OBO), then filters server-side in KQL |
| Web knowledge source | Bing grounding | Your search callable (`fabric_web_search=`) |
Direct Eventhouse rejects merge, merge-or-upload, and replacement upload before writing: stream
ingestion and record deletion cannot implement an atomic replacement. Explicit append requires
caller-guaranteed new, unique keys and must not be replayed after an unconfirmed write. A batch is
not a transaction. SDK keyword columns are prepared on append; refreshing existing documents and
their keyword columns through `SearchTable.build()`/`refresh()` is unsupported on direct Eventhouse.
For existing indexed rows use a backend with atomic document replacement. Direct Eventhouse data-key
rotation supports adding new keys (`reencrypt=False`, `retire_old_keys=False`), not rewriting
existing documents in place or retiring historical keys.

Endpoint paging follows short pages with service continuations, using the original caller's
authorization. Resume tokens are bound to the client instance, query and authorization. Direct
Eventhouse administrative ETag conditions are rejected; callers must serialize competing
unconditional admin writes. Buffered writes need the actual key field (`fabric_key_field` for
endpoints whose key is not `id`). Only explicitly retryable per-key failures are replayed;
missing, ambiguous and indeterminate outcomes require reconciliation.

Local vector search uses the field's declared metric; dot product uses an exact scan. Exhaustive
queries on compressed fields require retained originals and score those originals directly.
Non-exhaustive filtered compression requires `preFilter`; binary compression is cosine only,
and Euclidean compression is not supported.
