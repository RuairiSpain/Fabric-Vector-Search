# 11. Lakehouse indexes from the SDK

A Lakehouse query is a Spark job, which takes seconds. That is fine for batch work but too slow for
an interactive `SearchClient`. There are two ways to give Lakehouse indexes interactive latency
without moving the data out of OneLake.

## Option A: accelerated OneLake shortcut in an Eventhouse (no extra service)

1. In a KQL database, create a **OneLake table shortcut** to each Delta table: the source table, plus
   `<src>_vecindex_v<N>` and `<src>_veccentroids_v<N>` from the root package. Turn on **query acceleration**.
   Accelerated shortcuts index and cache the Delta data, so queries perform like native Eventhouse
   tables. They stay read-only and in sync with the Lakehouse.
2. Expose them under the names the SDK expects with stored functions: `<src>_VecIndex_v<N>`,
   `<src>_VecCentroids_v<N>` and `<src>_VecState`. The state function returns one active row with a `state`
   column, as written by the root package. For example,
   `.create function docs_VecIndex_v3() { external_table('docs_vecindex_v3') }`.
3. Point `SearchClient` at the Eventhouse as usual.

Acceleration adds Eventhouse cache storage and indexing compute. Size the hot period to the data you
search. The column-type mapping of Delta `array<float>` to `dynamic`, and Vector16 encoding on
accelerated external tables, have **not been validated live**. Test with notebook 05 before you rely
on it.

## Option B: reference search endpoint (`documents.server.SearchApp`)

By default the app serves the supported profile. To serve implemented experimental operations,
set `FABRIC_VECSEARCH_ENABLE_PREVIEW=1` before app construction and opt in separately for any
SDK clients that request them. Existing authentication and authorization always apply.

A small WSGI app that speaks the Azure AI Search REST shape. It loads the index into memory once,
using `LocalEngine` (the NumPy e-means IVF), and the SDK talks to it in endpoint mode:

```python
client = SearchClient("https://my-search-api.azurewebsites.net", "docs", AzureKeyCredential(key))
# or a token credential: SearchClient(url, "docs", ManagedIdentityCredential(), audience="api://my-search-api")
```

- `samples/lakehouse_endpoint_app.py` is an isolated loopback example with placeholder data loading.
  Its shared keys are perimeter checks, not caller, tenant or resource isolation.
- Ranked windows are not reused across requests. Each endpoint page performs a fresh authorized
  read. `POST /indexes/{name}/docs/index` writes are applied in memory. For durable
  writes, upload to the Lakehouse and reload, or use Eventhouse.
- A LocalEngine search uses one row snapshot to authorize, rank, count, facet, and project the
  response, including the remaining pages of that direct iterator. New requests see later
  writes; an in-flight read is not cancelled by a concurrent permission change. Searches and
  document lookups capture row references under the lock and copy only projected columns after
  releasing it, before any decryption. Writes replace owned rows rather than mutating them.
  `LocalEngine.docs` is a detached diagnostic copy, not a write interface.
- Memory: about 2 bytes × dims × rows with float16, or 4 bytes with float32. 1M × 1536 float32 is
  about 6 GB. Beyond a few million rows, use option A or the Rust `fvx_perf` searcher from
  `experiments/performance`.
- Shared access requires `resolve_principal(environ) -> VerifiedPrincipal | None` and
  `authorize_resource(principal, kind, name, operation) -> bool`. The operator must verify the
  caller and authorize the exact index or knowledge base and operation. An upstream gateway or a
  shared key alone does not meet this contract. The app does not verify tokens, isolate tenants,
  or independently authorize internal knowledge-base sources; only attach sources covered by the
  resource grant or independently authorized by vetted retrieval code.
  `VerifiedPrincipal(tenant_id, subject_id, query_source_authorization=None)` is the trusted
  adapter's output. Shared mode ignores the raw trimming header and uses only the assertion
  supplied by that adapter. Operations are `search`, `suggest`, `autocomplete`, `count`, `lookup`,
  `definition`, `index`, `retrieve` and `mcp`; kinds are `indexes` and `knowledgebases`.
- Shared mode uses exact configured index names. It rejects a global `index_definition` and
  does not use Eventhouse-pinned definitions. The resolved index must have the authorized name
  and the same physical table name by default. To use a differently named table, bind it in
  operator code with `index_tables={"public-index": "PhysicalTable"}`. Engine/database mappings
  and registry writers remain trusted.
- `vectorizer_credential=` is an optional operator-owned token credential, separate from the
  caller and backend identities. It does not replace [destination approval](14-sdk-tier3-agentic-and-multimodal.md#image-queries-multimodal).
- `isolated_trusted=True` is only for isolated, single-trust-domain samples and tests with no
  per-caller isolation requirement. It also needs a perimeter `authorize=` callback or explicit
  `allow_anonymous=True`. Shared mode does not allow anonymous access, elevated-read settings,
  optional trimming, or debug output.
- Writes (`POST docs/index`) and the index definition (`GET /indexes/{name}`) need a separate
  `authorize_write=` callable. Without it they return 403. The sample uses a query key for reads
  and an admin key for writes, compared with `hmac.compare_digest`.
- Other limits: request bodies over `max_body_bytes` (default 4 MiB) return 413; requests that carry
  an `Origin` header not listed in `allowed_origins` return 403; `debug` in a search body is ignored
  unless `allow_debug=True`; `$count` is security-trimmed for indexes with permission or
  sensitivity-label fields.
- Every app response, including `$count`, MCP notifications, and errors, sends
  `Cache-Control: no-store`.

## Which to choose

| | Option A: accelerated shortcut | Option B: reference endpoint |
|---|---|---|
| Extra service to run | No | Yes (Function, Container App) |
| Scale | Hundreds of millions of rows | Up to a few million rows per instance |
| Freshness | Follows the Delta table | Reload or in-memory writes |
| Latency | As in doc 10 | Sub-10 ms engine time in memory, plus the network |
| Status | Design, needs live validation | Implemented and tested with an in-process REST/WSGI transport |
