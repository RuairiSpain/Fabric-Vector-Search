"""The app between the user and the agent: checks the sign-in, gets an Eventhouse token for the user, calls the agent.

Only the identity of this app may call the agent. It needs Foundry Agent Consumer and the custom data action
.../agents/endpoints/UserIdentityImpersonation/action."""
import os

import httpx
from azure.identity import DefaultAzureCredential, OnBehalfOfCredential

AGENT_URL = os.environ["AGENT_URL"]     # https://<account>.services.ai.azure.com/api/projects/<project>/agents/<agent>/...
EVENTHOUSE_HOST = os.environ["EVENTHOUSE_HOST"]
app_identity = DefaultAzureCredential()
with open(os.environ["API_CERTIFICATE_PATH"], "rb") as pem:
    CERTIFICATE = pem.read()


def ask(question: str, user_token: str, user_object_id: str) -> str:
    """user_token: the access token your API received. user_object_id: the oid claim of that token.
    Validate the token (signature, issuer, audience, expiry) in your web framework before you call this."""
    exchange = OnBehalfOfCredential(os.environ["TENANT_ID"], os.environ["API_CLIENT_ID"], user_assertion=user_token,
                                    client_certificate=CERTIFICATE)
    headers = {
        "Authorization": "Bearer " + app_identity.get_token("https://ai.azure.com/.default").token,
        "x-ms-user-identity": user_object_id,
        # Only for SEARCH_IDENTITY=user:
        "x-client-eventhouse-token": exchange.get_token(f"https://{EVENTHOUSE_HOST}/.default").token}
    response = httpx.post(AGENT_URL, headers=headers, timeout=120, follow_redirects=False, json={
        "input": question, "stream": False,
        "background": False, "store": False})      # stored background requests can keep the forwarded headers on disk
    response.raise_for_status()
    body = response.json()
    if body.get("status") != "completed":
        raise RuntimeError("the agent could not answer; ask the user to sign in again")
    return "".join(part.get("text", "") for item in body["output"] for part in item.get("content") or [])
