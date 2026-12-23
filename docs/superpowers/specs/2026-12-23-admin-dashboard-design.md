# Local administrator dashboard

Status: design specification, awaiting written-spec review. No dashboard is implemented.

## Intent and scope

Provide a local administrator with index inventory, ingestion statistics, health recommendations, and
24-hour or seven-day query charts. The user authorized a Python server, selected local administration,
and delegated architecture and security decisions.

The server is an optional administration tool, not a search endpoint. Existing clients continue to
query Fabric directly. Implementation must update the no-server decision in `AGENTS.md` to document
this narrow exception. No MCP endpoint, shared hosting, or Azure AI Search connection is introduced.

The first version is read-only. It cannot change configuration, build, reindex, delete, run arbitrary
KQL, browse arbitrary files, or trigger health checks.

## Architecture

Use an optional `fabric-search[dashboard]` extra containing FastAPI, Uvicorn, and azure-identity.
Provide `python -m fabric_search.dashboard` as the local entry point. Keep implementation helpers
private and existing package imports standard-library-only. Telemetry collection itself needs no
web dependencies. Serve packaged HTML, CSS, JavaScript, and SVG charts without CDNs or external fonts.

Data flows from SDK producers to a separately provisioned Eventhouse telemetry table. The dashboard
reads that table, the existing registry, table statistics, and maintenance logs using an administrator
credential. Alias configuration is read from an explicitly selected local file.

The launch configuration fixes the Eventhouse, database, alias file, and telemetry destination.
Browser requests cannot change them. Reuse existing endpoint approval, identifier validation, and
KQL parameterization. Host approval must be supplied explicitly, never inferred from configuration.

## Views

| View | Metrics and details |
|---|---|
| Overview | Index count, documents/chunks, bytes, stale builds, failures, telemetry coverage |
| Inventory | Alias-to-index mapping, schema, redacted effective configuration, setting provenance, active version |
| Ingestion | Runs, status, duration, rows processed, chunks written, failed rows, rows/second, embeddings created/reused |
| Health | Check history, last measurement, sampled recall, drift, imbalance, age, recommendations and reasons |
| Queries | Volume, p50/p95/p99 latency, stage timings, failures, slow searches, zero-result rate |
| Diagnostics | Last refresh, denied/unavailable statistics, collector failures, queue drops, collection start |

Use index filters and UTC time ranges throughout. Default to 24 hours with five-minute buckets;
seven days uses hourly buckets. Show event count beside percentiles. Chart gaps remain gaps unless
successful collection establishes an empty bucket.

Distinguish source rows from searchable chunks. Existing `document_count` counts searchable rows,
including chunks. Source-document counts require reliable parent-key metadata; otherwise show
unavailable. Health-check counts mean recorded maintenance checks in the selected window.

Storage separates document-table bytes from vector-sidecar bytes and names the backend's size
measure. Unavailable statistics are not zero. Alias discovery covers the configured file only;
stored definitions and effective local overrides are displayed separately.

Inventory covers indexes in the selected Eventhouse registry, including indexes built from Lakehouse
sources. Standalone low-level Lakehouse stores without registry entries are not auto-discovered.

## Collection and event contract

Collection is explicitly enabled per producer; default behavior remains unchanged. Use one
versioned, append-only `FvsOperationalEvents` table, with a default 30-day retention configured by a
separate operator setup step, never by opening the dashboard.

An event contains a schema version, event ID, UTC timestamp, operation, index name, optional vector
field/version, success/failure category, duration, and allowlisted numeric measurements. Query events
may include search mode, first-result count, and available stage durations. Build events include
source rows, written chunks, failed rows, and embedding counters. Health events retain numeric
measurements, decision codes, thresholds, and measurement timestamps.

Do not capture query/filter text, vectors, documents, document IDs, user/group IDs, tokens, KQL,
continuation tokens, arbitrary debug dictionaries, raw exceptions, or skill output. Index and alias
names are operational metadata and appear only to the authorized administrator.

Account for lazy search execution: emit one initial-execution event when work actually runs, not
when an iterator is created or inspected repeatedly. Emit later page fetches separately. Async
wrappers must not double-count. Record rejected attempts without recording their identity or input.
End-to-end duration includes authorization and preparation; available stage timings remain separate.
Exclude idle time between iterator creation and consumption. Query charts count initial executions
only; page fetches have their own counters. Latency percentiles and zero-result rates use successful
initial executions; failures have a separate count and rate over all attempts. Zero-result means no
hits in the requested result window, not proof that no matching document exists. Slow means at least
1,000 ms of active execution, with the threshold displayed.

Deliver through a bounded, batched queue using an explicitly configured producer credential, never
a delegated user's token or the dashboard's credential implicitly. Producers require only the
necessary telemetry write permissions. Setup and reading use separate operator permissions; do not
broaden access to protected document or vector tables.

Deduplicate reads by event ID. Queue overflow and delivery failures produce sanitized warnings and
local diagnostic counters, not success-shaped results; they do not change search outcomes. Flush is
bounded at shutdown. Telemetry export must not recursively instrument itself.
Start with a 1,024-event queue, batches of at most 100, a five-second export interval, and a
two-second shutdown flush budget. Enqueue never performs network I/O or waits for space.

## Local security

Bind exclusively to IPv4 `127.0.0.1`; do not provide remote-bind or reverse-proxy modes. Disable
development reload, debug output, and automatic API documentation.

Require a fresh cryptographically random 256-bit bearer capability for every data/API request.
Deliver it to the opened browser in the URL fragment, remove the fragment immediately, and keep it
only in page memory. Never put it in query strings, cookies, browser storage, logs, or configuration.
Restarting the server invalidates it. Static assets contain no operational data.

Validate the exact numeric Host and allocated port. Reject foreign Origin values and cross-site
fetches. Enable no CORS. Use no-store responses, restrictive content-security policy, no framing,
no-referrer, and content-type protection. Escape untrusted metadata and render it as text.

Use the signed-in Azure CLI administrator credential by default, with no silent fallback to an
application identity. Obtain credentials server-side only. Failed authentication or authorization
is explicit; never substitute broader credentials. No Azure credentials reach browser code.

Render configuration through a positive allowlist, not a blacklist of secret-like names. Never
return raw alias files, environment values, authorization headers, or sensitive custom settings.
Bound request size, time range, result count, query timeout, refresh concurrency, and cache lifetime.
The host operating system and administrator's browser remain trusted; this is not multiuser isolation.

## Read behavior and limitations

Dashboard refreshes use fixed read queries and allowlisted metadata commands, with a 60-second
cache and no overlapping refresh per source. Health comes from existing measurements; stale or
absent reports remain explicitly stale or absent.

Query and build history starts after instrumentation is enabled. Uninstrumented clients are absent,
and the UI says so. Read compatible existing maintenance logs through a numeric-field projection,
never raw details. Deduplicate telemetry mirrors of those checks by operation ID; otherwise show
the sources separately rather than adding them.

Do not infer Fabric capacity units, money, global cache hit rates, or system-wide traffic from
client timings. No live Fabric compatibility or performance claims are made without live validation.

## Acceptance and delivery

Test exact-once lazy/async telemetry, failures, paging, deduplication, bucket boundaries, percentile
inputs, and unknown-versus-zero behavior. Verify that search results and exceptions remain unchanged.

Test loopback restrictions, capability/Host/Origin checks, hostile metadata, configuration allowlists,
credential separation, and exclusion of sensitive payloads. Test bounded queues and explicit partial
failure states. Exercise the packaged UI against deterministic fixtures, including an empty dataset.

Add current configuration and telemetry setup documentation, a dashboard sample, and feature-matrix
entries naming tests. Run targeted and full Python checks and existing generated-file checks.
Deliver implementation through a draft pull request; the owner merges.
