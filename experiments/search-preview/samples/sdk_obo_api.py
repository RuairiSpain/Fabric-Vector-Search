"""WSGI app factory for delegated Eventhouse reads; not a standalone authentication service.

The hosting application supplies a resolver that verifies the incoming principal, tenant and
user assertion, and a resource authorizer that grants that principal access to the index.
Never fill VerifiedPrincipal from unverified request headers.
Register the exact Eventhouse host using credentials.trust_kusto_hosts() in trusted startup
configuration before calling make_app; never derive the approval from query_uri.
"""
from fabric_vecsearch.preview.documents.server import SearchApp, VerifiedPrincipal


def make_app(query_uri, database, index_name, *, on_behalf_of, resolve_principal, authorize_resource):
    from fabric_vecsearch.preview.documents import SearchClient

    client = SearchClient(query_uri, index_name, None, database=database, on_behalf_of=on_behalf_of,
                          fabric_require_delegated_identity=True)

    def resolve(environ):
        principal = resolve_principal(environ)
        if isinstance(principal, VerifiedPrincipal) and principal.query_source_authorization:
            return principal
        return None

    if not callable(resolve_principal) or not callable(authorize_resource):
        raise ValueError("a verified principal resolver and resource authorizer are required")
    return SearchApp({index_name: client._rt.engine}, on_behalf_of=on_behalf_of,
                     fabric_require_delegated_identity=True, resolve_principal=resolve,
                     authorize_resource=authorize_resource)
