# 6. Identity and security

The SDK calls the Eventhouse directly, so the Eventhouse sees the identity whose token the SDK sends. There are two
ways to search for a person, and the choice is made on each call.

| | Agent mode | Delegated mode |
|---|---|---|
| Call | `search(q, user_id=...)` | `search(q, user_token=...)` or `user_assertion=...` |
| The Eventhouse sees | the application or agent | the user |
| Who applies the user's permissions | the SDK, with a filter in every part of the query | Eventhouse row-level security, and the SDK's filter as well |
| Users need access to the database | no | yes, *Viewer* |
| Vector search | uses the vector index | compares every row the user may read, because users cannot read the vector index tables |
| Trust | the application code has to pass the right user | a mistake in the application cannot show more than the user may read |

Use agent mode for large indexes and for users without access to Fabric. Use delegated mode when Fabric itself has to
enforce who reads what.

## Credentials

Any credential of `azure-identity` works. The SDK adds:

- `FabricNotebookCredential()` signs in as the identity of a Fabric notebook.
- `OnBehalfOf(tenant_id, client_id, ...)` exchanges the user's token for an Eventhouse token.
- `StaticTokenCredential(token)` sends a token you already have.

**Hosts are approved in code.** Call `trust_kusto_hosts("<host>")` at start-up for every Eventhouse. Azure OpenAI and
AI Services hosts are accepted; approve a gateway with `trust_cognitive_hosts("<host>")`. Skills and Web API or
Azure ML vectorizers need `allowed_skill_destinations` or `allowed_vectorizer_destinations`. Configuration files and
environment variables cannot approve a host.

## Agent mode

```python
from azure.identity import ManagedIdentityCredential
from fabric_search import SearchClient

client = SearchClient(eventhouse, "docs", ManagedIdentityCredential(), database="VectorsDB")
client.search("salary bands", user_id=object_id)
```

`user_id` is the Microsoft Entra object id of the user. Take it from a token you validated, or from the platform (in a
Foundry hosted agent, `get_request_context().user_id`). Never let the model choose it.

The SDK looks up the user's groups in Microsoft Graph with the application's identity, which needs the application
permissions `User.Read.All` and `GroupMember.Read.All`. It keeps the group ids of a user for 5 minutes, so removing
somebody from a group can take that long to reach their searches. Instead you can pass `group_ids=[...]`, which is used
as it is, or give the client an `identity_resolver`, a function that returns `(object id, group ids)`; its answers are
kept for 5 minutes too.

## Delegated mode

When your app has already exchanged the token for the Eventhouse:

```python
client.search("salary bands", user_token=eventhouse_token)
```

When your API holds the token that the user signed in with, let the SDK exchange it:

```python
from fabric_search.identity import OnBehalfOf

client = SearchClient(eventhouse, "docs", ManagedIdentityCredential(), database="VectorsDB",
                      on_behalf_of=OnBehalfOf(tenant_id, api_client_id, client_certificate_path="api.pem"))
client.search("salary bands", user_assertion=request.headers["Authorization"][7:])
```

The app registration needs the delegated permission `user_impersonation` of *Azure Data Explorer* with consent. The
exchange happens once per user until the token expires.

## No fallback to the application

- A user argument that is present but empty (`user_id=None`, `user_token=""`) is an error. It never becomes a search
  as the application.
- A user token that Eventhouse rejects is an error. The query is not sent again with another identity.
- `SearchClient(..., require_user_identity=True)` refuses every read that names no user. Use it in apps that only
  serve users.
- Without a user, an index with permission fields returns only documents marked for `"all"`.
- `elevated_read=True` reads every document, for administration tools. The client has to be created with
  `allow_elevated_read=True`.

## Permission fields

```python
SimpleField(name="users", type="Collection(Edm.String)", filterable=True, permission_filter="userIds")
SimpleField(name="groups", type="Collection(Edm.String)", filterable=True, permission_filter="groupIds")
```

A document is visible when one of these fields contains the user's object id, one of the user's groups or `"all"`.
A document with empty fields is visible to nobody. Your source has to supply the lists; the SDK does not copy
permissions from SharePoint or OneLake.

The rule is part of every query: vector and keyword search, counts, facets, suggestions, page look-ups and the
statistics that keyword scoring uses. So scores and counts do not reveal hidden documents either. It also limits the
length of a keyword query: see [long texts](03-queries.md#long-texts).

A third kind, `rbacScope`, holds scopes that your function `rbac_scope_resolver(user)` returns.

## Row-level security

Permission fields protect searches made through the SDK. Someone with access to the database can still query the table
with another tool. Row-level security makes the Eventhouse apply the same rule to every query:

```python
indexes.enable_row_level_security("docs", full_access_ids=[agent_object_id])
```

| Table | Who can read it |
|---|---|
| documents | everybody sees only the documents they may read, database administrators included |
| vector index, embedding cache | only the identities in `full_access_ids` and the one that made the call |

- `full_access_ids` are the identities that build the index and those that search in agent mode. Add no people.
- KQL can only test groups that are written in the policy. The command collects the groups used by the documents and
  labels, up to 2,000. Documents of a group that appears later stay hidden from its members until you run the command
  again. Run it after builds that can bring new groups.
- `build_index` protects the new table before it writes to it, and applies the policy again after the swap. If that
  fails, reads fail until you run `enable_row_level_security` again; they do not return unprotected rows.
- An Eventhouse refuses row-level security on a table that an update policy reads, unless that policy uses a managed
  identity. The update policy of this SDK does not, so the vector index must use `assign_mode="scheduled"`, the default.
  Row-level security does not work with `rbacScope` fields, and Eventhouse does not combine it with a restricted view
  access policy.

`disable_row_level_security` removes the policies.

## Sensitivity labels

```python
from fabric_search.indexes import SensitivityLabel

indexes.set_sensitivity_labels([
    SensitivityLabel(label_id="<guid>", name="Highly Confidential", allowed_principals=["<finance group id>"]),
    SensitivityLabel(label_id="<guid>", name="General", allowed_principals=["all"])])
```

`SearchIndex(sensitivity_label_field="label")` names the field with the label id of each document. Documents with a
label the user may not read are left out. Documents without a label are visible, unless the index sets
`unlabeled_documents="deny"`. With row-level security, run `enable_row_level_security` again after a change.
The list of labels is yours to maintain; it is not read from Microsoft Purview.

## Client-side encryption

```python
from fabric_search.indexes import EncryptionKey, SearchIndex

SearchIndex(name="docs", fields=fields, encryption_key=EncryptionKey(
    vault_url="https://my-vault.vault.azure.net", key_name="search"))
```

Fields that are only retrievable (not key, searchable, filterable, sortable, facetable or vector) are encrypted with
AES-256-GCM before they leave the client. The data key is stored in the database, wrapped by your Key Vault key. A value
is bound to its index, field and document, so it cannot be moved to another one. The identity needs *Key Vault Crypto
User*, and the client the `[crypto]` extra. Everything a query has to read (text, filters, vectors) relies on the
encryption at rest of Fabric.

Encrypted indexes work in agent mode only; delegated searches are refused.

**First key.** Create the first data key with one dedicated client that has `allow_key_initialization=True`, while
nothing else writes to the index, and with an identity that sees all rows. Turn the option off afterwards. The SDK
never creates a key to replace one it cannot read.

**New data key.** `rotate_data_key("docs")` uses a new key for documents written from then on. `build_index` writes all
documents again with it. Old keys stay in the registry: retained data and backups can still need them, so the SDK does
not delete them. Eventhouse offers no way to prove that a key is no longer used.

**New Key Vault key.** `rotate_encryption_key("docs", expected_key_ids=ids)` wraps the same data keys again. `ids` must
come from your own record of every data key id ever created for the index, not from the database. The call stops when
the two differ.

Keep that record, and a backup of the wrapped keys, outside the database, and keep every old version of the Key Vault
key enabled while any data, backup included, depends on it. If a key change is interrupted: stop all writers, compare
the registry with your record, and run the same call again with the same ids. If the active key record of an index with
documents is missing, restore it from the backup. Do not start a new key.

## What protects against what

| Risk | Protection |
|---|---|
| Injection through a query or filter | values are escaped, names are checked against the index, vectors are query parameters |
| A made-up user | the id comes from Microsoft Graph or Eventhouse with the user's own token, or from your code; the SDK does not read unverified token claims |
| One user's results shown to another | results, embeddings and rerank scores of a user's search are not cached, and its pages cannot be resumed; only the user's group ids are kept, for 5 minutes |
| Queries that do not use the SDK | database permissions, row-level security, and the [network](08-private-network.md) |
| A token sent to the wrong host | hosts are approved in code, tokens are requested for that host, redirects are not followed |
| Copies of the storage | encrypted fields |

An Eventhouse cannot tell which program sends a query. A person with *Viewer* can use any KQL tool, and an agent can use
the [Eventhouse MCP server](07-foundry-hosted-agent.md#mcp-from-foundry). Limit what such a query returns with row-level
security, and who can connect with permissions and the network.
