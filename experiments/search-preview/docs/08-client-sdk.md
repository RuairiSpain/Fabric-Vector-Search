# 8. Client SDK: Azure AI Search names on Fabric (`fabric_vecsearch.preview.documents`)

The Fabric alpha SDK uses the naming and request shapes of `azure.search.documents` where they
map to existing Fabric and local operations. Treat the two as separate backends, not interchangeable
services.

> **Preview.** The package path contains `preview`, and the API may change between releases. Pin the
> exact version.

## Use the supported profile

```python
from azure.identity import DefaultAzureCredential
from fabric_vecsearch.preview.documents import SearchClient
from fabric_vecsearch.preview.documents.credentials import trust_kusto_hosts
from fabric_vecsearch.preview.documents.models import VectorizedQuery
trust_kusto_hosts("<approved-id>.<region>.kusto.fabric.microsoft.com")  # trusted startup code
client = SearchClient("https://<id>.<region>.kusto.fabric.microsoft.com", "docs", DefaultAzureCredential(),
                      database="VectorsDB")

# query_embedding comes from your existing embedding pipeline and matches the indexed field.
results = client.search("reset my password",
                        vector_queries=[VectorizedQuery(vector=query_embedding, k_nearest_neighbors=50,
                                                        fields="contentVector")],
                        filter="category eq 'it'", select=["id", "title"], top=10, include_total_count=True)
for r in results:
    print(r["@search.score"], r["title"])
```

## Opt in to additional implemented features

In trusted process startup, `export FABRIC_VECSEARCH_ENABLE_PREVIEW=1` before constructing the
client/app. To revert, `unset FABRIC_VECSEARCH_ENABLE_PREVIEW` and recreate the client or restart
the app. Only literal `1` works. Sync and async follow the same rules. SDK-created children and
lazy paging inherit the setting. No per-request override, aliases or `.env` setting; hosted
services retain their own capabilities and authorization.

If migrating an existing `VectorizableTextQuery`/semantic caller, keep its options and explicitly
opt in, or supply raw vectors and remove experimental options, including a stored default scoring
profile. For an existing `SearchTable` in supported-only mode, use `mode="keyword", semantic=False`.
See the [matrix](12-sdk-feature-matrix.md) for feature requirements and refusals.

## Module map

| Azure AI Search | Fabric preview SDK | Notes |
|---|---|---|
| `azure.search.documents.SearchClient` | `fabric_vecsearch.preview.documents.SearchClient` | Has the same search, document, batch and buffered-sender methods |
| `azure.search.documents.models` | `...documents.models` | Includes `VectorizedQuery`, `VectorizableTextQuery`, `VectorFilterMode`, `QueryType`, thresholds and `HybridSearch` |
| `azure.search.documents.indexes.SearchIndexClient` | `...documents.indexes.SearchIndexClient` | Creates the Eventhouse table, Vector16 encoding, JSON mapping and registry entry |
| `azure.search.documents.indexes.SearchIndexerClient` | `...documents.indexes.SearchIndexerClient` | Each indexer is a Fabric notebook or pipeline job (`run_indexer`, `get_indexer_status`) |
| `azure.search.documents.indexes.models` | `...documents.indexes.models` | Includes `SearchIndex`, field helpers, `VectorSearch` and the HNSW, exhaustive KNN and e-means IVF algorithms |
| `azure.search.documents.aio` | `...documents.aio` | Async versions of the three clients |
| `azure.search.documents.knowledgebases.KnowledgeBaseRetrievalClient` | `...documents.knowledgebases` | `retrieve()` supports minimal effort and extractive data (planning and synthesis are tier 3) |
| `azure.core.exceptions.*` | `...documents.HttpResponseError` and the other exception classes | These subclass the azure-core types when azure-core is installed |

## Engines (where the query runs)

| Mode | How you select it | Best for |
|---|---|---|
| **Eventhouse direct** | An exact [operator-approved](09-sdk-authentication.md#direct-eventhouse-host-and-audience-binding) endpoint plus `database=` | Interactive search and RAG. Each search is one KQL round trip, and each later page is one small lookup. |
| **Endpoint** | Any other URL | Lakehouse indexes served by the reference server (doc 11). The URL can be any service that speaks the AI Search REST shape for `docs/search`. |
| **Local** | `fabric_engine=LocalEngine(index, documents)` | Tests, notebooks, and the engine inside the reference server. |

## What a search does (Eventhouse)

1. **Vectorize (client side).** `VectorizableTextQuery` text goes to the vectorizer named in the
   field's profile (Azure OpenAI with your Entra ID token, or a custom Web API). An LRU cache means
   repeated unprotected questions do not pay for the embedding call again.
2. **Rank (server side).** Before approximate retrieval, the SDK confirms the active sidecar state for
   each vector field. The ranking query applies the IVF probe, exact tail, BM25 and RRF as applicable.
   Sidecar candidates must match the current source revision and have a vector on that revision.
   An empty state uses exact scoring; an ambiguous or mismatched active state fails the search.
   The confirmed generation's dimensions and metric must match the vector field and query.
   Older sidecar schemas without `source_at` require rebuilding or explicitly using exhaustive search.
   The vector is sent as a declared query parameter, never as query text.
3. **Semantic rerank (optional, client side).** `query_type="semantic"` re-scores the top window (default
   50) from 0 to 4. That is the same scale as `@search.reranker_score`. The scorer is the reranker set in the
   semantic configuration (`fabric_reranker`) or a callable you pass to the client.
4. **Pages.** The ranked ids for the whole window are kept, so `by_page()` fetches only the next
   ids under the same backend identity. Legacy unprotected reads can resume from a ranked-id
   token; these tokens are for trusted use only, not a public authorization mechanism. Protected
   direct reads use the same iterator and do not support resume tokens. Hosted endpoint pages
   run a fresh request.

### Ordering before paging

`order_by` accepts retrievable scalar fields marked sortable, even when they are not in
`select`. Browse applies the filter and access policy, then sorts all eligible live documents
before applying the window (`id` ascending by default). Keyword, vector and hybrid searches
rank within a relevance pool capped at `max_window` (default 1,000), then apply the requested
fields with relevance as the tie-breaker. `max_window` is also the implicit recall per leg
when ordering by fields, up to the per-leg limits; explicit limits need not equal `max_window`.
`k_nearest_neighbors` accepts integers from 1 to 1,000 and `max_text_recall_size` integers from
1 to 10,000. Filtered, non-exhaustive `postFilter` can retrieve up to `5 × k`; compression
uses `ceil(k × oversampling)`. A derived vector cut above 50,000 candidates is rejected.
Ordering does not expand approximate probes, compression or post-filter candidate scope. The pool does not
depend on `top`, `skip`, or page size.

Numeric nulls sort last ascending and first descending. Eventhouse represents missing strings
as empty strings. Search-only `search.score()` / `search.score` keep default relevance
(omit the direction or use `desc`); explicit ascending score order is rejected. Keyword and
browse totals/facets cover matching documents. For a keyword-only query with rewrites, this
means each authorized match across the original and all rewrites, counted once. Vector/hybrid
totals and retrievable-result facets cover the authorized ranked pool, not the returned page.

When semantic ranking or scoring functions are used with field ordering, the client applies
these transforms to the bounded pool before sorting and slicing. An ordered browse cannot
use these client transforms, and ordered search requires retrievable scoring-function fields.
The ordering comparison preserves Eventhouse datetime values to 100 ns in this path.
Direct Eventhouse resolves the current source revision before authorization and refuses
ambiguous eligible revisions. Later pages recheck authorization; neither they nor repeated
hosted requests promise a cross-request snapshot.

The checked-in core `0.2.1` wheel can still run direct browse with the same current-row and
ambiguity checks. Indexed Eventhouse retrieval requires a core that confirms active state and
attests assignments by source revision; when either capability is missing, the SDK and
notebook backend reject indexed retrieval rather than silently switching to exact scoring.
Direct SDK callers can explicitly request exhaustive search instead.

## Results

Each item is a dict of the selected fields plus `@search.score`, `@search.reranker_score` (semantic only),
`@search.highlights` (always `None`; tier 2) and `@search.captions` (always `None`; tier 2).
`SearchItemPaged` supports iteration, `by_page()`, `get_count()`, `get_facets()` (`None`), `get_answers()` (`None`),
and the Fabric extension `get_debug_info()` (stage timings, index versions, and the KQL when `debug=True`).

## Differences you should know

| Topic | Azure AI Search | This SDK | Why |
|---|---|---|---|
| Default `select` | All retrievable fields | All retrievable **non-vector** fields; vectors only when selected | A 1536-d vector is about 15 KB of JSON per hit. |
| `top` and deep paging | `skip` up to 100,000 | `skip + top <= max_window` (default 1000) | Keeps every page a lookup. Narrow the result with a filter instead of paging deep. |
| HNSW parameters | Build a graph | Mapped to e-means IVF. `ef_search` ≤ 100 gives fast effort, ≤ 400 balanced, and higher values accurate. | Same intent, different index. |
| Index build | Immediate | New rows are searched exactly (the "tail") until the incremental or maintenance job assigns them | Results are always correct; the job keeps them fast. |
| Keys | API keys | Microsoft Entra ID only for Eventhouse. `AzureKeyCredential` is accepted only in endpoint mode. | Fabric has no data-plane keys. |
| Upload | Upsert by key | Streaming ingestion, then older rows of the same keys are deleted (`fabric_assume_new=True` skips the delete for bulk loads) | Kusto tables are append-only. |
| Text analysis | Lucene analyzers | A standard Unicode word tokenizer with English stop words and no stemming | Custom analyzers are tier 2. |

## Fabric extensions (all prefixed `fabric_`)

- `VectorizedQuery(..., fabric_effort="fast"|"balanced"|"accurate", fabric_nprobe=64)` sets the per-query
  speed/recall trade-off without a rebuild.
- `IvfEmeansAlgorithmConfiguration(parameters=IvfEmeansParameters(build_effort=..., search_effort=..., nlist=..., nprobe=...))`.
- `SearchIndex(fabric_source_table="ExistingTable")` maps the index onto an existing Eventhouse table
  (drop-in). The SDK never alters an existing table.
- `SemanticConfiguration(fabric_reranker=FabricRerankerParameters(...))` sets the model used for the
  semantic rerank.
- `search(..., fabric_page_size=25)`, `SearchClient(..., page_size=, max_window=, results_cache_max_age="00:00:30")`.
- `delete_index(name)` removes the index definition but keeps physical data.
  `fabric_drop_table=True` is unavailable in both profiles.
- `SearchIndexerClient.run_indexer()` returns the Fabric job instance id.

## Dedicated rerankers (0.3.1a1)

`FabricRerankerParameters(kind="feature" | "onnxCrossEncoder" | "cascade", cache_size=…, parallel_requests=…)`,
or `reranker=` with a `FeatureReranker`, `OnnxCrossEncoder`, `CascadeReranker` or `CachedReranker`. These replace
the LLM judge's network call for `query_type="semantic"`. Guide: [doc 16](16-sdk-fast-reranking.md).

## Tiers 2, 3 and 4 (0.3.0a1)

The same clients now cover the rest of the AI Search surface. Nothing changes for tier 1 code.

| Need | Guide |
|---|---|
| Facets, highlights, scoring profiles, Lucene syntax, analyzers, synonyms, suggest / autocomplete, compression, complex fields, indexers and skillsets | [13](13-sdk-tier2-relevance-and-ingestion.md) |
| Answers, captions, query rewrites, speller, image queries, knowledge bases (planning, synthesis, streaming), SharePoint / web sources, MCP | [14](14-sdk-tier3-agentic-and-multimodal.md) |
| Permission trimming, sensitivity labels, Eventhouse RLS, customer-managed keys | [15](15-sdk-tier4-security.md) |

The full list, with the behaviour differences from AI Search, is in [12](12-sdk-feature-matrix.md).

