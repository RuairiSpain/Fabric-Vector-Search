"""A Foundry hosted agent that answers from an Eventhouse index, with the permissions of the person who asks.

SEARCH_IDENTITY=agent   queries run as the agent; the SDK keeps what the user may read (user_id=)
SEARCH_IDENTITY=user    queries run as the user, with the Eventhouse token that the app forwards (user_token=)

The model writes the answer from passages that were already filtered. It never sees, or chooses, an identity."""
import asyncio
import logging
import os

from azure.ai.agentserver.core import get_request_context
from azure.ai.agentserver.responses import CreateResponse, ResponseContext, ResponsesAgentServerHost, TextResponse
from azure.identity import DefaultAzureCredential

from fabric_search import ClientAuthenticationError
from fabric_search.aio import KnowledgeBaseClient
from fabric_search.identity import trust_kusto_hosts

EVENTHOUSE_HOST = os.environ["EVENTHOUSE_HOST"]                 # xxxx.kusto.fabric.microsoft.com
TOKEN_HEADER = "x-client-eventhouse-token"
AS_USER = os.environ.get("SEARCH_IDENTITY", "agent") == "user"

trust_kusto_hosts(EVENTHOUSE_HOST)
app = ResponsesAgentServerHost()
knowledge = KnowledgeBaseClient(                                # one client for all users: it holds no user state
    f"https://{EVENTHOUSE_HOST}", os.environ.get("KNOWLEDGE_BASE", "support"),
    DefaultAzureCredential(),                                   # the agent identity
    database=os.environ["EVENTHOUSE_DATABASE"], require_user_identity=True)


def identity_of(context: ResponseContext) -> dict:
    """The user of this request, from what the platform and the app sent; never from the question."""
    if AS_USER:
        return {"user_token": context.client_headers.get(TOKEN_HEADER)}
    return {"user_id": get_request_context().user_id}


@app.response_handler
async def answer(request: CreateResponse, context: ResponseContext, cancellation_signal: asyncio.Event):
    question = await context.get_input_text()
    try:
        result = await knowledge.retrieve(question, output_mode="answerSynthesis", **identity_of(context))
    except (ClientAuthenticationError, ValueError) as error:    # no user, or an expired token: never retry as the agent
        logging.warning("search refused: %s", type(error).__name__)
        raise PermissionError("Sign in again to search.") from None
    sources = "\n".join(f"[{ref.id}] {ref.title or ref.key}" for ref in result.references)
    return TextResponse(context, request, text=f"{result.text}\n\n{sources}".strip())


if __name__ == "__main__":
    app.run()
