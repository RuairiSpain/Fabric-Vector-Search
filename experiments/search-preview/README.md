# fabric-vecsearch-preview — Fabric search SDK (alpha)

> **Preview.** Everything lives under the `fabric_vecsearch.preview` module path on purpose: the API is
> experimental, may change in any release, and is not covered by the root package's compatibility promise.
> Importing it emits a one-time `PreviewWarning`. Pin the exact version (`==0.9.0a1`).

## Choose a profile

The supported profile is the default for this **alpha SDK**, not a service support, parity or GA
claim. Browse, simple text, supplied vectors and hybrid queries work where the backend supports
them. For semantic ranking, query-time text/image vectorization, advanced query modes or
in-process ingestion and retrieval workflows, explicitly opt in:

```sh
export FABRIC_VECSEARCH_ENABLE_PREVIEW=1
# Recreate the client or restart the reference server after any change.
unset FABRIC_VECSEARCH_ENABLE_PREVIEW  # restore the supported-only profile
```

Only the literal `1` enables preview; this setting is not accepted from a `.env` file, alias,
HTTP request or SDK call. A hosted endpoint keeps its own profile and authorization. See the
[matrix and migration guide](docs/12-sdk-feature-matrix.md). Opt-in cannot enable direct Eventhouse
replacement, SDK ingestion on Eventhouse, or any security bypass.

The notebook client and the Azure AI Search-shaped SDK sit on top of `fabric_vecindex` in
**Eventhouse** or **Lakehouse**. Backend features differ; the notebook tools can maintain a
Lakehouse keyword index separately.

| Feature | Azure AI Search equivalent | Here |
|---|---|---|
| Metadata filters | `filter` (OData) | OData subset or `field()` builder → pandas / Spark SQL / KQL |
| Filter modes | `vectorFilterMode` pre / post / strictPost | `filter_mode` + adaptive nprobe + exact fallback |
| Similarity threshold | `vectorQueries[].threshold` | `VectorQuery.min_score`, `SearchRequest.min_score` |
| Paging and projection | `top`, `skip`, `select`, `count` | `top`, `skip`, `select`, `include_total_count` |
| Hybrid search | `search` + `vectorQueries`, RRF | BM25 + vector, weighted RRF (k = 60) |
| Multi-vector queries | several `vectorQueries`, `weight` | several `VectorQuery`, `weight` |
| Integrated query vectorization | vectorizer on the vector field | `Vectorizer` (Azure OpenAI / Foundry, callable); model is checked against the profile |
| Semantic ranker | `queryType=semantic`, `rerankerThreshold` | `rerank=True` (LLM 0–4, cross-encoder, or your own), `min_reranker_score` |
| Exhaustive kNN | `exhaustive=true` | `VectorQuery(exhaustive=True)` |
| Debug | `debug` | `debug=True`: chosen strategy, nprobe, selectivity, rows scanned, per-stage timings |

## New in 0.9.0a1

- **Add-only data-key rotation.** `SearchIndexClient.fabric_rotate_data_key(index, reencrypt=False)`
  adds a key for future writes. Historical wrapped keys stay available for `fvsenc:v2:<key id>:...`
  and legacy `fvsenc:v1:` values. Eventhouse does not support in-place re-encryption or retirement.
- **BM25 with trimming.** The average document length is computed over the rows the caller can
  see, like N and the document frequencies.
- **Predicates.** `source.where` and the indexer's `container.query` for `fabricEventhouseTable`
  go through the same check; the lists of `in`, `!in`, `has_any` and `has_all` must hold literals.
- **Build claims** that tie on ingestion time are ordered by etag, so every reader picks the same winner.

## New in 0.8.0a1: security fixes (breaking)

- The reference server (`SearchApp`) needs verified principal and resource authorization for
  shared use. Shared keys or anonymous access are only supported under the explicit
  `isolated_trusted=True` contract; writes also need `authorize_write=`. See [hosting](docs/11-sdk-lakehouse-endpoint.md).
- Env files accept only `FVS_*` names. Endpoints from configuration are checked: Kusto hosts for the
  Eventhouse, Azure OpenAI / AI Services hosts for models (trust a gateway in code with
  `credentials.trust_cognitive_hosts`).
- `source.where` must be one predicate; builds cannot take over another environment's index.
- See `CHANGELOG.md` for the full list.

## New in 0.7.0a1: environment variables for dev / test / prod

One alias file in Git, one set of variables per environment (`samples/aliases/fvs.env.sample` lists them all):

- **Deployment-wide** `FVS_*`: Eventhouse, database, workspace and lakehouse, embedding endpoint,
  deployment and dimensions, effort, re-index policy, reranker, identity, `FVS_ENV`, `FVS_ENV_FILE`.
- **Per alias** `FVS_<ALIAS>_*`: table, key, text, title, filters, columns, index suffix, change and
  delete columns, extra options (`FVS_SUPPORT_ARTICLES_TEXT=body`). They override the alias file.
- **Second index on the same table:** `target.index_suffix` / `FVS_<ALIAS>_INDEX_SUFFIX`; `build()` refuses
  to overwrite another index.
- `load_env_file()` for `.env` files and `SearchTable.check_environment()` to list what is set and flag
  misspelt names.

## New in 0.6.0a1: aliases

Keep every table, column, location and option in one alias file, then call a search table by its alias:

```python
st = SearchTable(alias="SupportArticles")    # reads fvs_aliases.json (or env FVS_ALIASES_FILE)
st.search("how do I reset my password", mode="keyword", semantic=False)
```

Shared settings go under `_defaults`, values can use `${ENV_VAR}` / `${ENV_VAR:-default}` so one file
serves dev, test and prod, and an alias with only `table` opens the saved definition. Three commented starting points are in `samples/aliases/` (the loader accepts `//` and `/* */`
comments and trailing commas):

| File | Use it to |
|---|---|
| `fvs_aliases.sample.jsonc` | See a worked file: `_defaults`, a full alias, a no-chunking alias, an Eventhouse source and a search-only alias, every part explained |
| `fvs_aliases.template.minimal.jsonc` | Start a new alias: only the required settings, with comments listing every default you get |
| `fvs_aliases.template.full.jsonc` | Look up or tune anything: every setting at its default, with its purpose, possible values and range |
| `fvs.env.sample` | Every environment variable for deployments, with values and purpose, including per-alias variables and a second index on one table |

See docs/17.

## New in 0.5.0a1: open a search table by name

After the first `build()`, other notebooks, jobs and apps only need the name. The table, columns and
options are saved in the Eventhouse and read back:

```python
from fabric_vecsearch.preview.simple import SearchTable
st = SearchTable.open("support_articles", eventhouse=EVENTHOUSE, database="VectorsDB")
st.search("how do I reset my password", mode="keyword", semantic=False)
st.reindex()                                 # retrain the e-means clusters only, no re-embedding
SearchTable.list(eventhouse=EVENTHOUSE, database="VectorsDB")
```

Rebuilds skip the embedding model for text that hasn't changed: each chunk's vector is kept under a hash of
the model settings and the exact text (`embedding.reuse_unchanged`, on by default), so
`st.build(rebuild=True)` re-reads every row but embeds only what changed. A model change re-embeds all.

Session overrides (`options='{"search": {"top": 25}}'`) are allowed for search, reranker, index thresholds,
effort, auth and change tracking; `save()` keeps them. Embedding, chunking, types and target are fixed at
build time. Identity is never saved: each caller signs in with its own `auth`. See docs/17.

## New in 0.4.0a1: `SearchTable`, the simple layer

The build and refresh workflows are experimental and require a supported **in-process LocalEngine**
target. They are not available against direct Eventhouse. Run the local demonstration with:

```sh
FABRIC_VECSEARCH_ENABLE_PREVIEW=1 python samples/simple_search_table.py
```

- **Generated names.** The index, data source, skillset, indexer and vector field are named from the
  table and columns. Results come back with your original column names.
- **Sensible defaults.** Cosine similarity, chunking (2,000 / 200), hybrid search, the in-process
  reranker, and automatic re-index thresholds.
- **One JSON string** (or dict, or `.json` file) overrides any option. Unknown keys are rejected with a
  "did you mean" hint.
- **Notebook and sample.** `notebooks/06_simple_search_table.ipynb` (build, then a scheduled refresh) and
  `samples/simple_search_table.py` (runs locally).

## New in 0.3.1a1: dedicated rerankers

The rerank step was the slowest part of a semantic query (an LLM call: several hundred ms to over a second).
It can now run in-process (docs/16):

- **`FeatureReranker`**: a learned lexical and retrieval feature model. About 5 ms for 50 passages
  (measured), and trainable on your judged queries.
- **`OnnxCrossEncoder`**: an int8 cross-encoder (MiniLM, bge-reranker) on CPU via onnxruntime, with
  query-aware passage trimming.
- **`CascadeReranker`**: feature over 50, then the cross-encoder over 20, optionally the LLM over 5, with
  early exit.
- **`CachedReranker`**: a score cache. A repeat query costs about 0.3 ms.
- **`parallel_requests`**: splits the LLM judge into concurrent calls when you keep it.

Configure them with `FabricRerankerParameters(kind=...)` on the semantic configuration; app code does not
change. Semantic queries now rerank the top `window` results whatever `top` is, as AI Search does.
Benchmark on your hardware with `python samples/sdk_fast_rerank.py`.

## New in 0.3.0a1: tiers 2, 3 and 4

Every Azure AI Search feature the SDK exposes now works on Fabric (feature matrix: docs/12).

- **Tier 2, relevance and ingestion** (docs/13):
  - facets, highlights and scoring profiles;
  - full Lucene syntax, analyzers (stemming, custom pipelines) and synonym maps;
  - suggest and autocomplete;
  - int8 and binary compression with rescoring, and truncation;
  - per-query filters, complex fields with `any` / `all` lambdas, and semantic captions;
  - an SDK indexer pipeline: OneLake, ADLS, Blob, Delta and Eventhouse sources, skillsets with
    chunking and embeddings, index projections and incremental change tracking.
- **Tier 3, agentic and multimodal** (docs/14):
  - semantic answers, query rewrites and the speller;
  - image queries (AI Vision, Foundry / AML and web API vectorizers);
  - knowledge base planning (low and medium effort), answer synthesis with citations, and
    streaming;
  - SharePoint (as the user), web and indexed OneLake / Blob knowledge sources;
  - an MCP endpoint for agents.
- **Tier 4, security** (docs/15):
  - document-level permission trimming from the user's Graph identity, with an Eventhouse RLS
    helper;
  - sensitivity-label trimming;
  - client-side AES-GCM encryption with Key Vault-wrapped keys.

Tests: 29 tier 1 SDK tests and 29 tier 2–4 tests (`tests/test_sdk_tiers.py`) 21 reranker tests (`tests/test_rerank.py`) and 14 SearchTable tests (`tests/test_simple.py`). No network is
used. Generated KQL is checked for structure; it has not yet been run on live Eventhouse.

## Client SDK with the Azure AI Search SDK's names (0.2.0a1)

`fabric_vecsearch.preview.documents` is a client SDK that mirrors `azure.search.documents`:
`SearchClient`, `SearchIndexClient`, `SearchIndexerClient`, `.models`, `.indexes.models`, `.aio`, and
`.knowledgebases` (agentic retrieval). To move an app from Azure AI Search, change the import and
configure the approved Eventhouse endpoint:

```python
from azure.identity import ManagedIdentityCredential
from fabric_vecsearch.preview.documents import SearchClient            # was: azure.search.documents
from fabric_vecsearch.preview.documents.credentials import trust_kusto_hosts
from fabric_vecsearch.preview.documents.models import VectorizedQuery

trust_kusto_hosts("<approved-id>.<region>.kusto.fabric.microsoft.com")  # trusted startup code
client = SearchClient("https://<id>.<region>.kusto.fabric.microsoft.com", "docs", ManagedIdentityCredential(),
                      database="VectorsDB")
for r in client.search("reset my password", top=10, filter="category eq 'it'",
                       vector_queries=[VectorizedQuery(vector=query_embedding, fields="contentVector",
                                                       k_nearest_neighbors=50)]):
    print(r["@search.score"], r["title"])
```

- **Fast.** One KQL round trip per search (IVF, fresh tail, BM25, RRF, deleted-document check and
  first-page documents together). Later pages are a single id lookup. Keep-alive HTTPS, a token cache,
  an embedding cache, and the vector sent as a query parameter. Imports only the standard library.
- **Identity.** Managed identity, service principal or `DefaultAzureCredential`. A direct
  Eventhouse client with `on_behalf_of=` requires a user assertion on every read; it never
  falls back to the service identity. See [authentication](docs/09-sdk-authentication.md).
- **Lakehouse.** Use an accelerated OneLake shortcut in an Eventhouse, or the reference endpoint
  (`documents.server.SearchApp`).
- **Tiers 2–4 built in 0.3.0a1.** See above and docs/12–15. The few things out of scope raise
  `PreviewFeatureNotAvailable` with the recommended path.
- **Expected latency** (modelled, balanced effort, 1536-d, ~8-node Eventhouse, first page of 10, p50):
  1M about 70 ms, 5M about 104 ms, 10M about 122 ms, 300M about 450 ms. Each next page is about 30 to 45 ms.
  See docs/10 for p95, page sizes, node counts and how to measure your own.

Docs: [08 client SDK](docs/08-client-sdk.md) · [09 authentication](docs/09-sdk-authentication.md) ·
[10 performance and latency](docs/10-sdk-performance-and-latency.md) · [11 Lakehouse](docs/11-sdk-lakehouse-endpoint.md) ·
[12 feature matrix](docs/12-sdk-feature-matrix.md) · [13 tier 2](docs/13-sdk-tier2-relevance-and-ingestion.md) ·
[14 tier 3](docs/14-sdk-tier3-agentic-and-multimodal.md) · [15 tier 4](docs/15-sdk-tier4-security.md) · [16 fast reranking](docs/16-sdk-fast-reranking.md) · [17 SearchTable](docs/17-simple-search-table.md). Samples: `samples/`. Benchmarks: `tools/latency_bench.py`, `tools/latency_model.py`.

## Contents

```
experiments/search-preview/
├── python/fabric_vecsearch/            top-level package (holds only the version)
│   └── preview/                        ← every public API is here
│       ├── client.py                   SearchClient: plan → retrieve → fuse → threshold → rerank → page
│       ├── request.py                  SearchRequest / VectorQuery / SearchResults
│       ├── profile.py                  SearchProfile + FilterTuning (admin settings, saved as JSON in OneLake)
│       ├── filters.py                  OData-subset parser, builder, compilers (pandas, Spark SQL, KQL)
│       ├── text.py                     tokenizer + BM25
│       ├── fusion.py                   weighted Reciprocal Rank Fusion
│       ├── vectorizers.py              Azure OpenAI / callable / hashing (test) vectorizers
│       ├── rerankers.py                LLM (0–4) / cross-encoder / callable rerankers
│       ├── validation.py               filtered recall and relevance reports
│       ├── backends/                   memory (NumPy), lakehouse (Spark), eventhouse (KQL)
│       └── documents/                  CLIENT SDK with azure.search.documents names (0.9.0a1)
│           ├── _search_client.py       SearchClient (search, suggest, autocomplete), paging, batches, buffered sender
│           ├── models.py               VectorizedQuery, image queries, QueryAnswerResult, QueryCaptionResult, ...
│           ├── indexes/                SearchIndexClient, SearchIndexerClient, index models
│           │   └── _indexer.py         SDK indexer: readers, field mappings, skills, index projections
│           ├── knowledgebases/         planning, synthesis, streaming; SharePoint / web / indexed sources
│           ├── aio/                    async clients
│           ├── credentials.py          managed identity, service principal, OBO, token cache
│           ├── _engine.py / _kql.py    Eventhouse (one-query KQL), endpoint (REST) and local engines
│           ├── _odata.py               full OData filters: paths, lambdas, geo, search.ismatch (KQL + Python)
│           ├── _query.py / _analysis.py  simple + Lucene syntax; analyzers, stemmers, synonym maps
│           ├── _relevance.py           facets, highlights, scoring profiles, captions, answers
│           ├── _quant.py               int8 / binary quantization, truncation, rescoring
│           ├── _llm.py / _ai.py        chat model (JSON, streaming), vectorizers, rewriter, speller
│           ├── _security.py / _crypto.py  permission + label trimming, RLS; client-side CMK
│           ├── server.py               reference AI-Search-shaped endpoint + MCP for knowledge bases
│           └── _stubs.py               feature registry (tiers 2-4) and the few out-of-scope items
├── tests/test_preview.py               25 tests; no Spark or Kusto needed
├── tests/test_sdk.py                   29 SDK tests (local engine, fake Kusto, real HTTP to the reference server)
├── tests/test_sdk_tiers.py             29 tier 2-4 tests (facets ... MCP, trimming, encryption); no network
├── tests/test_rerank.py                21 dedicated-reranker tests (feature, ONNX, cascade, cache); no network
├── tests/test_simple.py                14 SearchTable tests (options, naming, build, search, refresh); no network
├── samples/                            quickstart, OBO web API, Lakehouse endpoint, tier 2 tour,
│                                       indexer pipeline, agentic retrieval + MCP, permission trimming
├── tools/latency_model.py, latency_bench.py   latency estimates and live measurement
├── notebooks/01–05                     Fabric notebooks (profile + keyword index, filters, hybrid, rerank, validation)
├── tools/build_notebooks.py            regenerates the notebooks
├── docs/01–15                          feature guides (below); 08–15 cover the client SDK
└── pyproject.toml                      wheel: fabric_vecsearch_preview-0.9.0a1-py3-none-any.whl
```

## Quick start (5 minutes, no Fabric needed)

```python
import numpy as np, pandas as pd
from fabric_vecsearch.preview import SearchClient, SearchProfile, VectorQuery, MemoryBackend, field

df = pd.DataFrame({"id": ["a", "b", "c"], "category": ["news", "blog", "news"],
                   "content": ["fabric eventhouse release", "cooking pasta", "lakehouse vector search"],
                   "embedding": list(np.random.default_rng(0).standard_normal((3, 8)).astype("float32"))})
backend = MemoryBackend.from_pandas(df, text_fields=["content"], nlist=1, nprobe=1)
client = SearchClient(backend, SearchProfile(text_fields=["content"], filterable_fields={"category": "string"}))

r = client.search(search="vector search", vector_queries=[VectorQuery(vector=df.embedding[2])],
                  filter=field("category") == "news", top=2, select=["content"], debug=True)
print(r.results, r.debug["scoring"])
```

## Use it on Fabric (step by step)

1. **Prerequisite:** a vector index built by the root package (root notebook `01_full_index`).
2. **Build the wheels** (see *Developer setup*) and upload both to `Files/wheels/` in your Lakehouse:
   `fabric_vecindex-0.2.0-py3-none-any.whl` and `fabric_vecsearch_preview-0.1.0a1-py3-none-any.whl`.
3. **Create a Fabric Environment** with both wheels (plus `azure-kusto-data` for Eventhouse) and attach it
   to the notebooks. Spark executors need the wheels for the Lakehouse keyword index.
4. Import `notebooks/*.ipynb` into the workspace and run **01_profile_and_keyword_index**:
   - It saves the profile to `Files/vecsearch/<table>.profile.json`.
   - For a Lakehouse, it also builds the BM25 tables.
5. Query with **02_filtered_search**, **03_hybrid_search** and **04_rerank**.
6. Run **05_validation** with your real filters (and labelled queries, if you have them) to choose
   filter modes, thresholds and whether hybrid search or reranking pays off on your data.
7. Schedule `KeywordIndex.refresh()` (Lakehouse) next to the root `maintain()` job.

Python usage on Fabric:

```python
# In trusted notebook startup, before creating the client, for this experimental example.
import os
os.environ["FABRIC_VECSEARCH_ENABLE_PREVIEW"] = "1"

from fabric_vecindex.stores.lakehouse import LakehouseStore
from fabric_vecsearch.preview import (SearchClient, SearchProfile, VectorQuery,
                                      AzureOpenAIVectorizer, fabric_token_provider)
from fabric_vecsearch.preview.backends import LakehouseSearchBackend

store = LakehouseStore(spark, "docs")
client = SearchClient(LakehouseSearchBackend(spark, store, text_fields=["title", "content"]),
                      SearchProfile.load("/lakehouse/default/Files/vecsearch/docs.profile.json"),
                      vectorizer=AzureOpenAIVectorizer("https://<res>.openai.azure.com", "text-embedding-3-large",
                                                       1024, token_provider=fabric_token_provider()))
q = "reset password on mobile"
r = client.search(search=q, vector_queries=[VectorQuery(text=q)],
                  filter="category eq 'support' and year ge 2024", top=10, select=["title"])
```

## Developer setup

| Need | Version | Why |
|---|---|---|
| Python | 3.10–3.12 | matches Fabric runtimes |
| numpy, pandas | ≥ 1.24, ≥ 1.5 | core |
| root package `fabric_vecindex` | 0.1.0 (repo `src/`) | stores, centroids, nprobe presets |
| pytest | ≥ 8 (optional) | test runner; plain `unittest` also works |
| setuptools, wheel, build | latest | building the wheel |
| pyspark / azure-kusto-data | provided by Fabric | only for the Lakehouse / Eventhouse backends |

```bash
git clone <repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e . -e "experiments/search-preview[dev]"      # root package + preview, editable
python -m pytest -q experiments/search-preview/tests       # 83 tests (25 preview + 29 SDK + 29 tiers)
pip install -e "experiments/search-preview[all]"            # optional: azure-identity, cryptography, pypdf, deltalake
python experiments/search-preview/tools/build_notebooks.py # after editing notebook content
python -m build experiments/search-preview                 # -> experiments/search-preview/dist/*.whl
```

CI is in `.github/workflows/search-preview.yml`. It runs tests on Python 3.10–3.12, checks that the
notebooks are regenerated, builds and smoke-tests the wheel, and releases on `search-preview-v*` tags.

## Documentation

1. [Overview and parity map](docs/01-overview-and-parity.md): what is covered, what is not, and when to use it.
2. [Getting started on Fabric](docs/02-getting-started.md): the profile, the backends and first queries.
3. [Filters and filter modes](docs/03-filters.md): syntax, the planner, admin thresholds, null semantics, security.
4. [Hybrid search](docs/04-hybrid-search.md): BM25, the keyword index, RRF and weights.
5. [Vectorizers and rerankers](docs/05-vectorizers-and-rerankers.md): model checks, authentication, cost.
6. [Validation and tuning](docs/06-validation-and-tuning.md): reading the reports and tuning knobs.
7. [Limitations and road to GA](docs/07-limitations-and-roadmap.md).
8. [Client SDK](docs/08-client-sdk.md) · 9. [Authentication](docs/09-sdk-authentication.md) ·
   10. [Performance and latency](docs/10-sdk-performance-and-latency.md) · 11. [Lakehouse endpoint](docs/11-sdk-lakehouse-endpoint.md)
12. [Feature matrix](docs/12-sdk-feature-matrix.md) · 13. [Tier 2: relevance and ingestion](docs/13-sdk-tier2-relevance-and-ingestion.md) ·
    14. [Tier 3: agentic and multimodal](docs/14-sdk-tier3-agentic-and-multimodal.md) · 15. [Tier 4: security](docs/15-sdk-tier4-security.md) · 16. [Dedicated rerankers](docs/16-sdk-fast-reranking.md) · 17. [SearchTable, the simple layer](docs/17-simple-search-table.md)

## Status

- **Tested:** the in-memory backend and all planning, fusion, threshold, paging, rerank and filter
  compilation logic (25 tests, which also pass against the built wheel). The generated KQL is checked
  for its structure.
- **Not yet run on Fabric:** the Spark (`LakehouseSearchBackend`, `KeywordIndex`) and KQL
  (`EventhouseSearchBackend`) backends have not been executed against live services. Treat them as
  preview code until notebook 05 passes in your workspace.
