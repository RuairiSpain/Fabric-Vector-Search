# 9. Authentication: managed identity, service principal and on-behalf-of

Every client takes `credential=` exactly like the Azure SDK. Any object with
`get_token(*scopes)` works, so every `azure-identity` credential plugs in unchanged.

| Scenario | Credential | Scope the SDK requests |
|---|---|---|
| App in Azure (Functions, Container Apps, AKS, VM) | `ManagedIdentityCredential()` (system) or `ManagedIdentityCredential(client_id=...)` (user-assigned) | Eventhouse: `https://<approved-host>/.default` |
| Daemon or CI job | `CertificateCredential` (preferred) or `ClientSecretCredential` | Same |
| Developer laptop | `DefaultAzureCredential()` (`az login`) | Same |
| Fabric notebook | `FabricNotebookCredential()` (notebookutils) | Same |
| Query as the end user (RLS) | `on_behalf_of=OnBehalfOf(...)` and `query_source_authorization=<verified user assertion>` per read | Same, issued for the user |
| Embeddings and reranker | The same credential as the client | `https://cognitiveservices.azure.com/.default` |
| Indexers (Fabric jobs) | The same credential | `https://api.fabric.microsoft.com/.default` |

Helpers in `fabric_vecsearch.preview.documents.credentials`: `managed_identity()`, `service_principal()`,
`default_credential()`, `FabricNotebookCredential`, `StaticTokenCredential`, `CallableTokenCredential`,
`AzureKeyCredential` (endpoint mode only) and `OnBehalfOf`.

Tokens are cached per scope and refreshed 5 minutes before they expire, so the hot search path
never waits on Entra ID.

## Direct Eventhouse host and audience binding

Before making a direct SDK client, register each exact query hostname (including indexer
sources) in trusted startup code. This applies to both platform clusters and private gateways.

```python
from fabric_vecsearch.preview.documents.credentials import trust_kusto_hosts

trust_kusto_hosts("my-approved-id.my-region.kusto.fabric.microsoft.com")
```

Do not derive this approval list from `endpoint`, `FVS_EVENTHOUSE`, a registry entry, an
alias, a data-source connection string, or a request. Only HTTPS origins on port 443 are accepted.
Host approval does not grant the caller access to the database. Use the narrowest approval list
appropriate for the process's identity.

If your public-cloud runtime does not support cluster-scoped tokens, the operator may explicitly
allow the broader public Kusto scope for a named host via
`trust_kusto_hosts("my-approved-id.my-region.kusto.fabric.microsoft.com", allow_generic_audience=True)`.
Then pass `audience=KUSTO_SCOPE` to the direct client, or `fabric_kusto_audience=KUSTO_SCOPE`
to `SearchTable`, `SearchTable.open()` or `SearchTable.list()`. There is no automatic SDK
fallback after an identity or HTTP error, and sovereign hosts require cluster-scoped tokens.
Native indexer sources use cluster scope; if a source cannot use it, use an operator-owned
`fabric_kusto_factory` configured for that approved source. Custom credential and transport hooks
must respect the requested scope and not redirect authenticated requests.

## Permissions to grant

| Identity | Needs |
|---|---|
| Search app (managed identity or service principal) | **Viewer** on the KQL database to search. **Ingestor** on the table (or database) to upload. **Admin** on the database only for `SearchIndexClient` create and delete. |
| Same identity, if it vectorizes | **Cognitive Services OpenAI User** on the Azure OpenAI or Foundry resource |
| Same identity, for indexers | **Contributor** on the Fabric workspace that holds the notebook or pipeline |
| End users (OBO) | **Viewer** on the KQL database. RLS policies decide which rows they see. |

Grant the KQL database roles with management commands, for example
`.add database VectorsDB viewers ('aadapp=<app-id>;<tenant-id>')`, or in the Fabric portal.

## On-behalf-of and row-level security

The Azure AI Search SDK passes the user's token as `query_source_authorization` (header
`x-ms-query-source-authorization`) for permission-filtered queries. This SDK keeps that keyword:

```python
from fabric_vecsearch.preview.documents import SearchClient
from fabric_vecsearch.preview.documents.credentials import OnBehalfOf

obo = OnBehalfOf(tenant_id, api_client_id, client_certificate_path="api.pem")  # or client_secret= / client_assertion_func=
client = SearchClient(query_uri, "docs", None, database="VectorsDB", on_behalf_of=obo,
                      fabric_require_delegated_identity=True)

results = client.search("travel policy", query_source_authorization=incoming_user_token, top=10)
```

How it works:

1. Your API verifies the user's token (including issuer, audience, tenant, expiration and required
   claims) and authorizes access to the requested resource. It supplies that user's assertion.
2. The SDK exchanges it once per user for an Eventhouse token. The OBO credential is cached for each user
   in a bounded LRU (keyed by a SHA-256 of the token; the raw token is never used as a key).
3. The search runs **as that user**. Eventhouse applies the user's database permissions and any
   `row_level_security` policy on the table. The policy is a KQL function that can use
   `current_principal_is_member_of(...)`, so the user only sees rows they are allowed to see.
4. A direct Eventhouse client with `on_behalf_of=` requires the assertion on search, count, lookup,
   suggest and autocomplete. Missing assertions or broker failures cannot fall back to the app
   credential. Paging within one iterator uses the same backend credential; protected direct reads
   do not issue or accept stateless continuation tokens.

App registration: add the **Azure Data Explorer** delegated permission `user_impersonation` to your API's
registration and grant admin consent.

Use `fabric_require_delegated_identity=True` when RLS is a requirement: construction then fails
without a direct Eventhouse engine and OBO. Use a separate service-identity client for writes and
maintenance. Delegated searches do not use shared IVF tables: they rank against the source under
the user identity (scanning vector codes for compressed indexes). Client-side encrypted indexes
and hosted knowledge bases on a delegated SearchApp are not supported in this mode. AI enrichment
credentials are separate from the data-plane user credential; approve those processors separately.

SDK document trimming ([tier 4](15-sdk-tier4-security.md)) is not backend RLS. An explicitly
supplied `fabric_identity_resolver=` can support document trimming on a service-identity client.
In hosted endpoint mode, the SDK sends the configured API credential and forwards a separate
query source assertion on all read routes; backend authorization is the server's responsibility.
The OBO [sample](../samples/sdk_obo_api.py) is a factory that requires verification and resource
authorization callbacks rather than trusting a request header.

### Cost of OBO on latency

The first query per user pays one token exchange, typically a few tens of milliseconds. Later queries
use the cached token. Eventhouse RLS policies add the cost of the policy function to every query, so
keep the policy a simple filter on an indexed column.
