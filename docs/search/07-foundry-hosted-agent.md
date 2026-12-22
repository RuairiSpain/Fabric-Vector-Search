# 7. Search from a Foundry hosted agent

`fabric-search` runs inside the container of the agent. There is no search service between the agent and the
Eventhouse. The complete example is in [samples/foundry_hosted_agent](../../samples/foundry_hosted_agent), and the
[architecture diagram](../02-architecture.md#components) shows every part with the code inside the agent.

```text
user ──sign-in──▶ your app ──app identity──▶ Foundry ──▶ agent container ──▶ Eventhouse
                     │  x-ms-user-identity: object id of the user        (as the agent, user_id=)
                     └─ x-client-eventhouse-token: token of the user     (as the user, user_token=)
```

## Which identity is it?

In a hosted agent, `ManagedIdentityCredential()` and `DefaultAzureCredential()` return tokens of the **agent
identity**. This is a special kind of service principal that Foundry creates for the agent. It is not the managed
identity of the Foundry project. Give the agent identity its permissions:

| Permission | For |
|---|---|
| *Viewer* on the KQL database (share the item, or `.add database <name> viewers`; no workspace role) | searching |
| `full_access_ids` in `enable_row_level_security` | searching for users in agent mode when row-level security is on |
| *Cognitive Services OpenAI User* on the Azure OpenAI resource | embedding the query, chat models |
| Microsoft Graph `User.Read.All` and `GroupMember.Read.All` (application) | looking up groups for `user_id=`; not needed with `group_ids=` |

A workspace role of Contributor or higher makes an identity administrator of the databases. Do not give the agent one.

## The user reaches the agent through your app

Your app signs the user in, validates the token and calls Foundry with **its own** identity. That identity needs
*Foundry Agent Consumer* on the agent, and the data action
`Microsoft.CognitiveServices/accounts/AIServices/agents/endpoints/UserIdentityImpersonation/action`, which no built-in
role contains. Give both to the app only: whoever has them can name any user. Users need no role in Foundry.

**Agent mode.** The app sends the object id of the user in `x-ms-user-identity`. In the container:

```python
from azure.ai.agentserver.core import get_request_context

results = client.search(query, user_id=get_request_context().user_id)
```

**Delegated mode.** The app also exchanges the user's token for an Eventhouse token (on-behalf-of) and sends it in a
header that starts with `x-client-`. Foundry passes such headers on to the container and does not pass on
`Authorization`:

```python
results = client.search(query, user_token=context.client_headers.get("x-client-eventhouse-token"))
```

If the header is missing, `search` raises. The agent must return that error to the app, which signs the user in again.
It must not search with its own identity instead.

## Rules for the agent code

- Read the identity from the request, in your code. The search tool that the model sees has one argument, the query.
- Keep tokens out of prompts, tool results, logs, traces and stored conversations.
- Take both headers from the same validated sign-in, and never copy them from headers that the browser sent.
- Forwarded tokens are not refreshed. Split long work into several requests.
- Create one `SearchClient` when the container starts and share it. It holds no state of a user.
- Create the client with `require_user_identity=True`.

## MCP from Foundry

This package has no MCP server. A Foundry agent can still reach the same Eventhouse through MCP in two ways:

| | [Eventhouse MCP server](https://learn.microsoft.com/en-us/fabric/real-time-intelligence/mcp-remote-eventhouse) (Microsoft, preview) | An MCP server that you write |
|---|---|---|
| The agent gets | tools that list tables, write KQL and run it | a search tool with one argument, the query |
| Uses this SDK | no: the model writes its own KQL, without the ranking and the permission filter of the SDK | yes: your server calls `SearchClient` |
| Who limits the documents | database permissions and row-level security only | the SDK, as in this guide |
| You run | nothing | the server |

Add either of them to the agent as an
[MCP tool](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/tools/model-context-protocol).

The Eventhouse MCP server runs KQL that a model wrote. Never connect it with an identity that is in `full_access_ids`,
such as the agent identity in agent mode: row-level security lets that identity read every document. Use an identity
with its own, smaller permissions. Neither way has been tested with this package.

## Test it before release

1. Sign in as two users with different permissions and compare the results.
2. Leave out the token header: the agent must fail without a query in `.show queries`.
3. Send an expired token: the same.
4. Ask the model to search "as" another person: the results must not change.

Microsoft documentation:
[token forwarding](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/use-on-behalf-of-flow).
Foundry's own delegation through a toolbox is the default that Microsoft recommends when a managed tool can do the
job. Token forwarding is for agent code that calls the API itself, which is the case here.
