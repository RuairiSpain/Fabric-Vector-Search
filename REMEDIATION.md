# Remediation status

Record of a security review of version 0.x. The findings that remain as limits in 1.0 are described in the
[feature matrix](docs/search/12-feature-matrix.md#not-available) and in
[Identity and security](docs/search/06-identity-and-security.md). The HTTP server named below no longer exists.

This is an offline-verified source revision, not a deployable release. “Fixed” below means the
source and local contracts changed; it does not imply live-service verification.

| Finding | Disposition |
| --- | --- |
| H1 | Fixed: direct Eventhouse access requires exact operator-approved hosts and defaults to cluster scope. Generic Kusto is opt-in where supported and refused in hosted Search. |
| H2 | Fail closed: direct Eventhouse DEK retirement is unavailable without enforceable writer fencing. Historical keys remain readable; retention is not erasure. |
| M1 | Fail closed: direct Eventhouse does not re-encrypt documents in place without atomic replacement. |
| M2 | Supported subset: explicit `reencrypt=False` adds a key for future writes; existing ciphertext remains readable. |
| M3 | Add-only rotation no longer scans ciphertext or reports a completion count. Re-wrapping is separate from changing a data key. |
| M4 | Fail closed: fast Delta writes, including compaction, require external writer exclusion without TTL takeover. The legacy claim log is unused, not automatically trimmed. |
| M5 | Safe fallback: Core and Preview use numeric cluster probes. Latest eligible revision is selected before the final probe test. Key-based pruning is deferred pending a verified generation-wide invariant and live measurements. |
| M6 | Fixed: one expanded text budget covers restricted Eventhouse scoring, rewrites, and main/vector text filters. Statistics remain caller-visible only. |
| L1 | Unchanged: Spark `array<float>` / `array<double>` support was not broadened. Live Spark validation remains pending. |
| L2 | Fixed: caught-up Spark tails unpersist; delete-only CDF changes still suppress stale IDs. |
| L3 | Fixed: wrapped-key reads filter the exact index namespace before aggregation, then honor latest tombstones. |
| L4 | Fixed: pushdown accepts a bounded scalar grammar and allowlisted calls; the indexer checks source columns. |
| L5 | Fixed locally: explicit tag lookup, annotated tag peeling, and branch fallback only on HTTP 404. Workflow actions are pinned to commit SHAs, checked in the core workflow. |
| L6 | Fixed locally: duplicate compaction is bounded and counts only confirmed removals with visible replacements. |
| Search and suggestion sort validation | Fixed: `SearchClient.suggest` shares ordinary search's schema and direction checks. HTTP `/search` accepts a comma-separated `orderby` string or an array of strings; `/suggest` accepts a comma-separated string. Shared mode returns HTTP 400 with `invalid order_by` for invalid sort types, clauses, or fields, without disclosing field names or sortable status. Other errors retain their existing handling, and isolated trusted HTTP and direct SDK callers receive detailed sort diagnostics. Endpoint-backed servers without a locally bound schema still reject ordered suggestions before forwarding; unordered suggestions still pass through. |

**Compatibility.** Configure exact host approval and fast Delta writer coordination before rollout.
Use `reencrypt=False` for add-only rotation. Narrow queries above the restricted text budget.
Refresh existing stored Eventhouse search functions through guarded publication or rebuild; optional
hash-partitioned storage remains supported without relying on its string key for lookup.
Sort clauses take an optional case-insensitive `asc` or `desc` (default `asc`), with fields applied
in the supplied order. The existing search score aliases remain search-only.

**Offline checks.** Core: 70 passed (including fake action-ref tests, from the prior pass).
Search Preview: 235 passed with `PYTHONHASHSEED=0`, including six sort contract tests using synthetic data and errors,
a fake Eventhouse connection, in-process HTTP, and a mocked upstream endpoint. These tests verify
generated Eventhouse ordering and the reference server contract, not query execution on live
Fabric or behavior of third-party hosted endpoints. The unrelated
`test_chunked_build_search_refresh` failed once in an unseeded run and passed in isolation.
Performance: 30 passed, 7 skipped (native module or local Delta/Arrow dependencies unavailable).
Generated KQL is current.

**Release gates.** Live Eventhouse behavior, Fabric identity/tenant isolation, Spark and Delta
integration, pruning metrics and deployment remain unverified. Existing wheels were not rebuilt or
attested and do not establish release evidence. CI release evidence still needs verification.
