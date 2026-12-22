# 15. Tier 4: permission trimming, sensitivity labels and customer-managed keys

## Document-level permissions (AI Search `permission_filter`)

```python
SearchIndex(name="docs", permission_filter_option="enabled", fields=[
    ...,
    SimpleField(name="userIds", type="Collection(Edm.String)", filterable=True, permission_filter="userIds"),
    SimpleField(name="groupIds", type="Collection(Edm.String)", filterable=True, permission_filter="groupIds")])

client = SearchClient(eventhouse_uri, "docs", ManagedIdentityCredential(), database="VectorsDB",
                      on_behalf_of=OnBehalfOf(tenant_id, api_client_id, client_assertion_func=get_assertion))
client.search("salary bands", query_source_authorization=user_access_token)
```

How a request is trimmed:

1. **Resolve the user.** The SDK exchanges the user's token (OBO) for Microsoft Graph and reads
   `/me` (the object id) and `/me/getMemberObjects` (every transitive group). Graph validates the
   token, so the SDK never trusts an unverified JWT. Each new read resolves membership again.
   Graph and token-service propagation delays still apply.
2. **Trim server-side.** A trimming predicate is added to every part of the query: each vector
   leg, BM25, facets, counts and page lookups. A document is visible when a permission field
   holds one of the user's ids or `"all"`. In KQL this is
   `set_intersect(todynamic(userIds), dynamic([...]))`.
3. **Run as the user.** The query also runs with the user's OBO credential, so any Eventhouse
   row-level security policy applies too (defence in depth).

Enforcement rules:

- **No token** (on a non-delegated client with permission fields): only `"all"` documents are
  visible. The legacy `tokenOptional` setting no longer bypasses trimming. Permission fields
  must be uniquely named, top-level, filterable `Collection(Edm.String)` fields with kind `userIds`,
  `groupIds`, or `rbacScope`. Index creation and loading reject unsupported declarations, including
  `disabled` with declared permission fields and `enabled` without them.
- **Elevated read** (all documents, for admin tools) needs `fabric_allow_elevated_read=True` on
  the client and `x_ms_enable_elevated_read=True` on the call; unavailable in delegated mode.
- **Paging:** protected direct reads use a single iterator; they do not accept or issue resume
  tokens. Eventhouse page fetches carry the same resolved predicate and backend identity. A local
  iterator projects its original authorized row snapshot. A read already in progress is not a
  new authorization check; do not keep a protected pager across callers or requests. Hosted pages
  are fresh requests to the server.
- `get_document`, `get_document_count`, `suggest` and `autocomplete` apply the same trimming.
  On direct Eventhouse reads, these operations select the current revision per document key
  before SDK trimming and user filters. Revision selection uses the columns declared in the bound
  index, the ingestion timestamp computed on the source row, and (for suggest/autocomplete) only
  the SDK-managed analyzer columns needed by the selected match fields. Those analyzer columns
  never enter the response projection; extra physical columns are ignored. All declared top-level
  fields must exist in the Eventhouse source, even for a count or narrow selection. An analyzed
  match also requires its SDK-managed column to exist. If eligible current revisions cannot be
  confirmed, the SDK returns an error rather than partial results or a count.
  Eventhouse registration and SDK read binding reject a declared top-level field with the same
  name as a generated analyzer column, or two searchable paths that generate the same column.
  This also applies to existing and pinned definitions. Rename the overlapping field or path
  and reconcile its physical columns and analyzed data before using that definition. Unrelated
  names are not reserved by this check.
- **Field disclosure:** search, lookup and suggestions recursively project retrievable fields.
  Suggest/autocomplete default to retrievable searchable suggester leaves; explicitly requesting
  a hidden source, highlight or facet is rejected. Semantic output and reranking require
  retrievable semantic source fields. Lexicon correction is disabled for protected reads.
  A non-retrievable field is not a secrecy boundary: configured search, filter, sort and ranking
  behavior can still reveal matches or ordering. Do not make secrets searchable or filterable.
- **rbacScope fields** need `fabric_rbac_scope_resolver=fn(token) -> [scopes]`.
- **Testing:** `fabric_identity_resolver=fn(token) -> (oid, [groups])` replaces Graph in tests or
  custom identity systems.
- **Caching:** `SearchApp` does not reuse result windows, and the SDK does not request Eventhouse
  result caching. HTTP responses send `Cache-Control: no-store`. Built-in query embedding and reranking-score caches are bypassed on protected
  reads. Operator-supplied processors are trusted and must observe their own retention policy.
- **Eventhouse query completion:** native REST queries request deferred partial-failure reporting
  and require the v1 `QueryStatus` table. Missing or failed status raises before any result
  table is returned; custom connection implementations must provide the same guarantees.

### Eventhouse row-level security (server-side)

`SearchIndexClient.fabric_enable_row_level_security("docs")` creates an RLS function and policy
that keep only the rows whose `userIds` contain `current_principal_details()["ObjectId"]` or
`"all"`. Queries that run as the user (OBO) are then trimmed by Eventhouse itself, even outside
the SDK. Group membership stays in the SDK predicate, because KQL cannot test a caller's
membership against a group list stored per row.

## Sensitivity labels

```python
SearchIndex(..., fabric_sensitivity_label_field="sensitivityLabel")
index_client.fabric_set_sensitivity_labels([
    FabricSensitivityLabel(label_id="<highly-confidential-guid>", name="Highly Confidential",
                           allowed_principals=["<finance-group-id>"]),
    FabricSensitivityLabel(label_id="<general-guid>", name="General", allowed_principals=["all"])])
```

- Documents carry the Microsoft Purview label id; the indexer can map it from your source.
- The label policy, stored in the registry, says who may read each label.
- Documents whose label the user may not read are trimmed. Documents with no label stay visible,
  unless the index sets `fabric_sensitivity_label_unlabeled="deny"`. Use "deny" when every
  document should carry a label, so that a failed labelling step hides documents instead of
  exposing them.
- Pass `fabric_sensitivity_labels=[...]` to a client to pin the policy in code.

## Customer-managed keys (`encryption_key`)

```python
SearchIndex(..., encryption_key=SearchResourceEncryptionKey(key_name="search-cmk", vault_uri="https://<kv>.vault.azure.net"))
```

- **Encrypted fields:** every field that is retrievable but not searchable, filterable, sortable
  or facetable (and not the key or a vector). These fields are encrypted on the client with
  AES-256-GCM before upload and stored as `fvsenc:v2:<key id>:...` strings (values written before
  0.9 are `fvsenc:v1:...` and belong to key `k0`; both are read).
- **Binding:** values are bound to the index, the field and the document key, so ciphertext
  copied to another document fails to decrypt.
- **The data key:** a random 256-bit key is stored wrapped in the registry. Wrapping and unwrapping
  transfer the plain data key between the SDK and Key Vault over TLS. The SDK keeps no persistent
  plaintext DEK cache; each encrypt/decrypt use rereads the registry and asks the wrapper, with
  reuse only across fields under the same key in one document. A missing/retired key or denied
  unwrap fails the next such use once the backing systems reflect the change. There is no
  zeroization guarantee, retroactive revocation of returned plaintext, cancellation of operations
  already holding a key, or guarantee about the backing provider's propagation delays.
- **Key creation:** direct Eventhouse requires the operator-only `fabric_allow_key_initialization=True`
  on a dedicated `SearchClient` for the first upload or recovery of an interrupted first upload.
  Use only with a credential that can see all physical rows (no RLS-limited count), authoritative
  registry reads, and an external writer stop covering all uploads and key operations. The SDK
  requires a confirmed zero count and absence of an active record. If the only version is a valid
  `k0`, it reuses that exact wrapped key. It never creates a key to decrypt or silently replaces a
  tombstone, unreadable/ambiguous record or missing populated pointer. Turn the opt-in off after
  initialization; it is an operator attestation, not a distributed lock or authorization grant.
- **Key Vault calls:** the built-in wrapper requires a public Azure Key Vault HTTPS origin on
  port 443 and the fixed Vault audience. A stored versioned `kid` must name that vault and key.
  Historical versions of the same key remain usable until rewrapped or disabled. A supplied
  `fabric_key_wrapper` is trusted operator code responsible for its own remote calls.
- **Re-wrapping (Key Vault key rotated):**
  `SearchIndexClient.fabric_rotate_encryption_key(index, expected_key_ids=ids)` rewraps the
  independently inventoried set without changing the DEKs. `ids` must come from the index's
  authoritative recovery ledger, not a listing of the current `FvsRegistry`. The SDK requires
  an exact match with the visible version records (including the active ID), verifies each exact
  record and refuses missing, extra, ambiguous or deleted records. If the scope or inventory is
  unverified, including a legacy active-only layout, do not rewrap.
- **Data-key rotation:** `SearchIndexClient.fabric_rotate_data_key(index, reencrypt=False)`
  adds a key for future writes. Historical wrapped keys remain in `dataKeyVersion` and must
  remain unwrap-capable while any current or retained copy of the data depends on them.
  `reencrypt=True` (the default) and `retire_old_keys=True` are rejected before any work begins:
  Eventhouse does not provide the atomic replacement or enforceable write fencing these
  operations need. A scan that finds zero old values would not prove retirement is safe.
  Add-only rotation scans no documents; `remaining` is `None` (not measured).
- **Migration:** the SDK has no in-place DEK migration or retirement workflow. If all existing
  ciphertext must use a fresh key, plan a separately controlled rebuild into a new index, with
  source reconciliation and validation before cutover. Budget for a full read, decrypt or source
  reload, encrypt, re-ingest, rebuild of derived indexes, and overlapping storage. This does not
  erase historical ciphertext or wrapped keys in retained data, registry history, or backups. A
  bulk re-ingest without an IVF rebuild can shift the corpus past the active watermark and force
  exact-tail scoring until the index catches up.
  Do not disable the old wrapping-key versions while anything still depends on them. Serialize
  re-wrap and other administrative key changes with first uploads and rotations.
- **Permissions:** the client identity needs Key Vault *Crypto User* (wrap and unwrap).
- **What is not covered:** searchable and filterable fields, and vectors, cannot be encrypted on
  the client because the engine must read them. They rely on OneLake and Eventhouse encryption at
  rest, and on Fabric workspace customer-managed keys where your capacity supports them. Put
  secrets in retrievable-only fields.
- **Requirement:** the `cryptography` package (`pip install fabric-vecsearch-preview[crypto]`).

### Recover an interrupted key change

1. Stop all document writers, initializers, and key/registry maintenance for the index. Keep all
   referenced Key Vault versions enabled and unwrap-capable, including those in retained backups.
   Maintain an independent, access-controlled ledger and recoverable backup tied to the cluster,
   database and index: record every allocated ID (including version-only orphans), the active and
   version record identities, and original **wrapped** envelopes (`kid`, `alg`, wrapped `value`,
   `keyId` when present). Update and verify it after each serialized key operation, including an
   interrupted operation, before resuming writers. Retain the ledger, wrapped records, and required
   vault versions for as long as any active or retained ciphertext may require them. A fresh
   live listing alone cannot bootstrap a complete legacy ledger. `FvsRegistry` setup does not
   configure or prove retention; verify its effective retention and independent backup coverage.
   Do not dump DEKs, ciphertext
   documents, tokens or credentials into key metadata backups, logs, tickets, or build artifacts.
2. Inspect exact-name registry observations, including tombstones. A lost acknowledgement is not
   a reason to overwrite a record or mint a replacement DEK. If the index is authoritatively empty
   and the only version is the original `k0`, retry first upload with the dedicated initializer.
   If the pointer is missing for a populated or unknown index, stop: an operator must recover the
   exact original active and corresponding historical wrapped records under the same index and
   IDs from trusted registry history/backups. The SDK exposes no arbitrary import API.
3. For partial rewrap with a known active key, retry with the original `expected_key_ids` under the
   same exclusion. It matches and validates the current records, rewraps the same DEKs and publishes the
   active envelope last; a different active/version envelope is accepted for recovery only when
   both unwrap to the same DEK. If verification fails, stop and reconcile exact registry records.
   Do not retry add-only rotation until the first attempt's active record and its version are
   reconciled; a version-only orphan must be retained, not retired.
4. Confirm exact matching active/version readback and test representative pre- and post-rotation
   ciphertext using the intended operating identity before resuming writes. Recovery does not
   retire any data key or vault version, re-encrypt documents, or change ciphertext.

## Threat model summary

| Threat | Mitigation |
|---|---|
| Filter or query injection | Values are escaped; field names are allow-listed against the index; vectors are query parameters; regex runs in RE2 |
| Forged identity claims | Identity comes from Graph with an OBO token; unverified JWT claims are never used |
| Cross-user cache leaks | No shared ranked windows; protected direct iterators retain only their request's policy and results |
| Stolen storage or exports | Retrievable-only secrets are AES-GCM encrypted with a Key Vault-wrapped key |
| Over-privileged app identity | OBO runs queries as the user; Eventhouse RLS adds a server-side check |
| Inferring hidden documents from scores or counts | BM25 statistics and `$count` are computed over the documents the caller may read |
| Token or content sent to the wrong host | Kusto requires independent operator approval of the exact host and defaults to its cluster audience. The public generic scope is separately approved and explicitly selected; sovereign endpoints require cluster scope. Storage and Vault use platform destinations and service audiences; custom indexer skills and AML/Web API vectorizers need a code-approved HTTPS origin/audience binding. SDK HTTP does not follow redirects. Host approval is not tenant or resource authorization. Custom transports must not follow redirects. |
| Open reference endpoint | Shared `SearchApp` requires verified-principal and resource callbacks; local isolated samples explicitly opt out of shared operation. See [hosting contract](11-sdk-lakehouse-endpoint.md). |

Restricted Eventhouse BM25 uses visible rows for term statistics and sampled average length;
it does not reuse unrestricted or shared ACL statistics. One request budget covers the original
query, rewrites, and `search.ismatch` / `search.ismatchscoring` in the main and vector override
filters, even on requests without a scoring leg. It rejects more than 64 expanded terms/prefixes
or 512 expanded predicate and scoring clauses (including field and score-group fan-out) before
rendering KQL. Caller input is checked before asking for rewrites; generated legs are checked
together with that input before vectorization or search execution. Narrow requests above the limit.
