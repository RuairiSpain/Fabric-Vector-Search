"""Credentials: managed identity, service principal, on-behalf-of (OBO) and friends.

Every client takes `credential=` exactly like the Azure AI Search SDK. Anything with
`get_token(*scopes) -> AccessToken(token, expires_on)` works, so all azure-identity
credentials plug in unchanged:

    from azure.identity import ManagedIdentityCredential, ClientSecretCredential, DefaultAzureCredential

The helpers below only save imports and add the two things the AI Search SDK does not
need but Fabric does:

* `FabricNotebookCredential`   - token from notebookutils inside a Fabric notebook.
* `OnBehalfOf`                 - exchanges an end user's token for an Eventhouse token, so
                                 the query runs AS THE USER and Eventhouse row-level security
                                 policies apply (the plumbing for RLS; trimming logic is tier 4).

Tokens are cached per scope and refreshed 5 minutes before they expire, so a hot search
path never waits on Entra ID.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict, namedtuple
from typing import Callable, Dict, Optional, Tuple

from ._destinations import check_kusto_endpoint, https_destination, trust_kusto_hosts
from ._errors import ClientAuthenticationError

AccessToken = namedtuple("AccessToken", ["token", "expires_on"])

# Direct Eventhouse uses the approved cluster's scope by default. This public-cloud generic
# scope is an explicit compatibility choice, not an automatic retry.
KUSTO_SCOPE = "https://kusto.kusto.windows.net/.default"
FABRIC_API_SCOPE = "https://api.fabric.microsoft.com/.default"
COGNITIVE_SERVICES_SCOPE = "https://cognitiveservices.azure.com/.default"

REFRESH_MARGIN_SECONDS = 300


class AzureKeyCredential:
    """API key. Fabric itself has no API keys: this is only for `endpoint=` mode, when the
    SDK talks to your own hosted search endpoint (an Azure Function or Container App that
    you protect with a key). Same name and shape as azure.core.credentials.AzureKeyCredential."""

    def __init__(self, key: str):
        if not key:
            raise ValueError("key must be a non-empty string")
        self._key = key

    @property
    def key(self) -> str:
        return self._key

    def update(self, key: str) -> None:
        self._key = key


class StaticTokenCredential:
    """A bearer token you already have (tests, or a token handed over by your own auth layer)."""

    def __init__(self, token: str, expires_on: Optional[int] = None):
        self._t = AccessToken(token, int(expires_on or time.time() + 3600))

    def get_token(self, *scopes, **kwargs):
        return self._t


class CallableTokenCredential:
    """Wraps fn(scope) -> token string (or AccessToken)."""

    def __init__(self, fn: Callable[[str], object], lifetime_seconds: int = 3000):
        self._fn, self._life = fn, lifetime_seconds

    def get_token(self, *scopes, **kwargs):
        out = self._fn(scopes[0] if scopes else "")
        if isinstance(out, tuple):
            return AccessToken(*out[:2])
        return AccessToken(str(out), int(time.time() + self._life))


class FabricNotebookCredential:
    """Token from the Fabric notebook identity (notebookutils). Only works inside Fabric
    notebooks; use a managed identity or service principal everywhere else."""

    def get_token(self, *scopes, **kwargs):
        if not scopes:
            raise ValueError("FabricNotebookCredential requires an explicit scope")
        scope = scopes[0]
        audience = "kusto" if scope == KUSTO_SCOPE else scope.removesuffix("/.default")
        try:
            import notebookutils  # type: ignore
            tok = notebookutils.credentials.getToken(audience)
        except ImportError as e:
            raise ClientAuthenticationError("FabricNotebookCredential only works inside a Fabric notebook; "
                                            "use ManagedIdentityCredential or a service principal") from e
        return AccessToken(tok, int(time.time() + 3000))


def _identity():
    try:
        import azure.identity as ai  # type: ignore
        return ai
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError("this credential needs azure-identity: add the [identity] extra "
                          "(fabric-vecsearch-preview[identity])") from e


def managed_identity(client_id: Optional[str] = None, **kwargs):
    """System-assigned (client_id=None) or user-assigned managed identity."""
    ai = _identity()
    return ai.ManagedIdentityCredential(client_id=client_id, **kwargs) if client_id else ai.ManagedIdentityCredential(**kwargs)


def service_principal(tenant_id: str, client_id: str, client_secret: Optional[str] = None,
                      certificate_path: Optional[str] = None, **kwargs):
    """Service principal with a secret or (preferred) a certificate."""
    ai = _identity()
    if certificate_path:
        return ai.CertificateCredential(tenant_id, client_id, certificate_path, **kwargs)
    if client_secret:
        return ai.ClientSecretCredential(tenant_id, client_id, client_secret, **kwargs)
    raise ValueError("give client_secret= or certificate_path=")


def default_credential(**kwargs):
    """DefaultAzureCredential: env vars, workload identity, managed identity, az login, ..."""
    return _identity().DefaultAzureCredential(**kwargs)


class OnBehalfOf:
    """On-behalf-of flow for user-context queries (the plumbing for row-level security).

    Your API receives the signed-in user's access token (audience = your API). Pass it to
    search(..., query_source_authorization=user_token) - the same keyword the Azure AI
    Search SDK uses for permission-filtered queries. The SDK exchanges it once per user
    (cached until expiry) for an Eventhouse token and runs the query as that user, so
    Eventhouse row-level security policies and table permissions apply.

        obo = OnBehalfOf(tenant_id, api_client_id, client_secret=...)   # or client_certificate_path=
        client = SearchClient(endpoint, "docs", credential=ManagedIdentityCredential(), on_behalf_of=obo)
        client.search("contract terms", query_source_authorization=request.headers["Authorization"][7:])

    Requirements: your API's app registration has the Kusto / Azure Data Explorer delegated
    permission (user_impersonation) with admin consent, and users have viewer rights on
    the KQL database. Direct Eventhouse clients configured for OBO reject missing assertions;
    use a separately configured service-identity client for maintenance.
    """

    def __init__(self, tenant_id: str, client_id: str, client_secret: Optional[str] = None,
                 client_certificate_path: Optional[str] = None, client_assertion_func: Optional[Callable[[], str]] = None,
                 max_users: int = 1024, credential_factory: Optional[Callable[[str], object]] = None):
        self.tenant_id, self.client_id = tenant_id, client_id
        self._secret, self._cert, self._assert = client_secret, client_certificate_path, client_assertion_func
        if not isinstance(max_users, int) or max_users < 0:
            raise ValueError("max_users must be a nonnegative integer")
        self._max = max_users
        self._factory = credential_factory  # tests / custom token brokers: fn(user_assertion) -> credential
        self._lock = threading.Lock()
        self._creds: "OrderedDict[str, object]" = OrderedDict()

    def _make(self, assertion: str):
        if self._factory:
            return self._factory(assertion)
        ai = _identity()
        kw = {"user_assertion": assertion}
        if self._cert:
            kw["client_certificate"] = self._cert
        elif self._assert:
            kw["client_assertion_func"] = self._assert
        elif self._secret:
            kw["client_secret"] = self._secret
        else:
            raise ValueError("OnBehalfOf needs client_secret, client_certificate_path or client_assertion_func")
        return ai.OnBehalfOfCredential(self.tenant_id, self.client_id, **kw)

    def credential_for(self, user_assertion: str):
        if user_assertion.lower().startswith("bearer "):
            user_assertion = user_assertion[7:]
        key = hashlib.sha256(user_assertion.encode()).hexdigest()  # never keep raw tokens as dict keys
        with self._lock:
            cred = self._creds.get(key)
            if cred is not None:
                self._creds.move_to_end(key)
                return cred
            cred = TokenCache(self._make(user_assertion))
            self._creds[key] = cred
            while len(self._creds) > self._max:
                self._creds.popitem(last=False)
            return cred


class TokenCache:
    """Thread-safe per-scope token cache around any credential. Refreshes ahead of expiry."""

    def __init__(self, credential):
        self.credential = credential
        self._lock = threading.Lock()
        self._tokens: Dict[str, Tuple[str, float]] = {}

    def token(self, scope: str) -> str:
        now = time.time()
        hit = self._tokens.get(scope)
        if hit and hit[1] - now > REFRESH_MARGIN_SECONDS:
            return hit[0]
        with self._lock:
            hit = self._tokens.get(scope)
            if hit and hit[1] - time.time() > REFRESH_MARGIN_SECONDS:
                return hit[0]
            try:
                at = self.credential.get_token(scope)
                token, expiry = at.token, float(at.expires_on)
                if not isinstance(token, str) or not token or not expiry > time.time():
                    raise ValueError("a nonempty, unexpired access token is required")
            except Exception as e:  # map any credential failure to one error type
                raise ClientAuthenticationError(f"could not get a valid token for {scope}") from e
            self._tokens[scope] = (token, expiry)
            return token

    def get_token(self, *scopes, **kwargs):  # a TokenCache is itself a credential
        tok = self.token(scopes[0])
        return AccessToken(tok, int(self._tokens[scopes[0]][1]))


# Hosts that may receive a Cognitive Services token (and the text sent for embedding, chat or
# reranking). Extend in code with trust_cognitive_hosts(); there is deliberately no environment
# variable or option for it, so configuration files cannot widen it.
COGNITIVE_HOST_SUFFIXES = (".openai.azure.com", ".cognitiveservices.azure.com", ".services.ai.azure.com",
                           ".openai.azure.us", ".cognitiveservices.azure.us", ".openai.azure.cn",
                           ".cognitiveservices.azure.cn")
_TRUSTED_COGNITIVE_HOSTS: set = set()


def trust_cognitive_hosts(*hosts: str) -> None:
    """Allow extra host names (exact match, e.g. an APIM gateway) for Azure OpenAI / AI Services calls."""
    _TRUSTED_COGNITIVE_HOSTS.update(h.lower().strip() for h in hosts if h)


def check_cognitive_endpoint(url: str) -> str:
    """Raise unless url is https on an Azure OpenAI / AI Services host (or a host trusted in code)."""
    u, _ = https_destination(url)
    host = u.hostname
    if host not in _TRUSTED_COGNITIVE_HOSTS and not host.endswith(COGNITIVE_HOST_SUFFIXES):
        raise ValueError("endpoint is not an HTTPS Azure OpenAI / AI Services endpoint "
                         f"({', '.join('*' + s for s in COGNITIVE_HOST_SUFFIXES[:3])}, ...). For a gateway, "
                         "call fabric_vecsearch.preview.documents.credentials.trust_cognitive_hosts(host) in code")
    return url


def cognitive_headers(credential, url: str) -> Dict[str, str]:
    """Headers for an Azure OpenAI / AI Services call, after checking the endpoint."""
    check_cognitive_endpoint(url)
    return auth_headers(credential, COGNITIVE_SERVICES_SCOPE)


def auth_headers(credential, scope: str) -> Dict[str, str]:
    """Authorization headers for a credential: api-key for key credentials, bearer otherwise."""
    if credential is None:
        return {}
    key = getattr(credential, "key", None)
    if key is not None and not hasattr(credential, "get_token"):
        return {"api-key": key}
    if not isinstance(credential, TokenCache):
        raise TypeError("internal: wrap credentials in TokenCache first")
    return {"Authorization": "Bearer " + credential.token(scope)}


def wrap(credential):
    if credential is None or isinstance(credential, TokenCache):
        return credential
    if hasattr(credential, "get_token"):
        return TokenCache(credential)
    if getattr(credential, "key", None) is not None:
        return credential
    raise TypeError("credential must be a TokenCredential (has get_token) or an AzureKeyCredential")


__all__ = ["AccessToken", "AzureKeyCredential", "StaticTokenCredential", "CallableTokenCredential",
           "FabricNotebookCredential", "OnBehalfOf", "TokenCache", "managed_identity", "service_principal",
           "default_credential", "KUSTO_SCOPE", "FABRIC_API_SCOPE", "COGNITIVE_SERVICES_SCOPE",
           "trust_cognitive_hosts", "check_cognitive_endpoint", "cognitive_headers", "trust_kusto_hosts",
           "check_kusto_endpoint"]
