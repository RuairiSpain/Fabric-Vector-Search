# Hosted agent that searches with the permissions of the user

| File | Runs in |
|---|---|
| `main.py` | the agent container |
| `backend.py` | your app, which signs users in and calls the agent |

**Before you deploy**

1. Build an index and a knowledge base named `support` with a chat model
   ([guide 5](../../docs/search/05-knowledge-bases.md)).
2. Give the index permission fields and turn on row-level security
   ([guide 6](../../docs/search/06-identity-and-security.md)).
3. Build the wheel into this folder: `python -m pip wheel --no-deps -w samples/foundry_hosted_agent .`
4. Deploy the container as a hosted agent with container protocol 2.0.0, and set `EVENTHOUSE_HOST`,
   `EVENTHOUSE_DATABASE`, `KNOWLEDGE_BASE` and `SEARCH_IDENTITY`.
5. Give the agent identity and the identity of the app the permissions in
   [guide 7](../../docs/search/07-foundry-hosted-agent.md).

| `SEARCH_IDENTITY` | Queries run as | The app sends |
|---|---|---|
| `agent` | the agent identity, filtered by the SDK | `x-ms-user-identity` |
| `user` | the user | `x-ms-user-identity` and `x-client-eventhouse-token` |

This sample has been run locally with the agent server library and a simulated Eventhouse. It has not been deployed to
Foundry.
