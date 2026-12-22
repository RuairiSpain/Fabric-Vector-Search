"""Reference search endpoint (WSGI) speaking the Azure AI Search REST shape.

Use it to serve a LAKEHOUSE index to the SDK's endpoint mode with interactive latency:
it loads the index into memory once (MemoryBackend: e-means IVF in NumPy) and answers

    POST /indexes/{name}/docs/search          GET  /indexes/{name}/docs/{key}
    POST /indexes/{name}/docs/suggest         GET  /indexes/{name}/docs/$count
    POST /indexes/{name}/docs/autocomplete    POST /indexes/{name}/docs/index
    GET  /indexes/{name}
    POST /knowledgebases/{name}/retrieve      POST /knowledgebases/{name}/mcp   (Model Context Protocol)

Responses carry @search.facets, @search.answers, @search.highlights, @search.captions,
@search.rerankerScore and @odata.count like AI Search. No result windows are cached across requests.

In shared deployments the operator must supply a verified principal resolver and a resource
authorizer. The app does not provide tenant isolation or verify identity itself.
- isolated_trusted=True is only for isolated, single-trust-domain use. authorize= in that mode
  is a perimeter check, not per-caller access control; anonymous use also needs allow_anonymous=True.
  Endpoint-backed indexes cannot accept suggestion ordering without a locally bound schema.
- Writes (POST docs/index) and the index definition (GET /indexes/{name}) need authorize_write=;
  without it they return 403.
- Bodies larger than max_body_bytes return 413. Requests with an Origin header not in
  allowed_origins return 403 (browsers cannot call the app cross-site unless you allow it).
- "debug" in a search body is ignored unless allow_debug=True.
- $count is security-trimmed when the index has permission or sensitivity-label fields.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence
from urllib.parse import parse_qs

from ._capabilities import preview_enabled, require_preview
from .exceptions import (ClientAuthenticationError, HttpResponseError, PreviewFeatureNotAvailable,
                         ResourceNotFoundError)
from ._query.plan_builder import InvalidOrderBy
from ._rest import from_rest_body
from ._engines.engine import EndpointEngine
from ._search_client import SearchClient

MCP_PROTOCOL = "2025-06-18"


@dataclass(frozen=True)
class VerifiedPrincipal:
    """Result of operator verification; never construct directly from unverified request headers."""
    tenant_id: str
    subject_id: str
    query_source_authorization: Optional[str] = field(default=None, repr=False)


class SearchApp:
    def __init__(self, engines: Dict[str, object], *, vectorizer: Optional[Callable] = None,
                 vectorizer_credential=None,
                 reranker: Optional[Callable] = None, authorize: Optional[Callable[[dict], bool]] = None,
                 cache_size: int = 0, max_window: int = 1000, knowledge_bases: Optional[Dict[str, Any]] = None,
                 authorize_write: Optional[Callable[[dict], bool]] = None, allow_anonymous: bool = False,
                 isolated_trusted: bool = False,
                 resolve_principal: Optional[Callable[[dict], Optional[VerifiedPrincipal]]] = None,
                 authorize_resource: Optional[Callable[[VerifiedPrincipal, str, str, str], bool]] = None,
                 index_tables: Optional[Dict[str, str]] = None,
                 max_body_bytes: int = 4 * 1024 * 1024, allow_debug: bool = False,
                 allowed_origins: Sequence[str] = (), **runtime_kwargs):
        self._preview_enabled = preview_enabled()
        if isolated_trusted:
            if resolve_principal is not None or authorize_resource is not None:
                raise ValueError("choose isolated_trusted or shared authorization, not both")
            if not callable(authorize) and not allow_anonymous:
                raise ValueError("isolated_trusted needs authorize= or explicit allow_anonymous=True")
        elif (not callable(resolve_principal) or not callable(authorize_resource) or allow_anonymous
              or allow_debug or runtime_kwargs.get("fabric_permission_enforcement", "strict") != "strict"
              or runtime_kwargs.get("fabric_allow_elevated_read")):
            raise ValueError("shared SearchApp needs resolve_principal= and authorize_resource=, "
                             "strict read policy, and no anonymous, elevated or debug access")
        if not isolated_trusted and "index_definition" in runtime_kwargs:
            raise ValueError("shared SearchApp does not accept a global index_definition")
        self.engines = dict(engines)
        tables = dict(index_tables or {})
        if tables.keys() - self.engines.keys() or any(not isinstance(t, str) or not t for t in tables.values()):
            raise ValueError("index_tables must bind configured indexes to table names")
        self.isolated_trusted = isolated_trusted
        self.resolve_principal = resolve_principal
        self.authorize_resource = authorize_resource
        self.authorize = authorize
        self.authorize_write = authorize_write
        self.max_body_bytes = int(max_body_bytes)
        self.allow_debug = bool(allow_debug)
        self.allowed_origins = {o.rstrip("/").lower() for o in allowed_origins}
        self.kbs = dict(knowledge_bases or {})
        if vectorizer_credential is not None and not callable(getattr(vectorizer_credential, "get_token", None)):
            raise TypeError("vectorizer_credential must be an operator-supplied token credential")
        self._clients = {n: SearchClient._from_profile(
                             self._preview_enabled, "http://local", n, None, fabric_engine=e, vectorizer=vectorizer,
                             reranker=reranker, max_window=max_window, _protected_reads=not isolated_trusted,
                             _expected_table=tables.get(n, n) if not isolated_trusted else None,
                             _vectorizer_credential=vectorizer_credential, **runtime_kwargs)
                         for n, e in self.engines.items()}
        if not isolated_trusted and any(isinstance(c._rt.engine, EndpointEngine) for c in self._clients.values()):
            raise ValueError("shared SearchApp requires engines that resolve index metadata locally")
        if self.kbs and (runtime_kwargs.get("fabric_require_delegated_identity")
                         or any(c._rt.require_delegated for c in self._clients.values())):
            raise ValueError("delegated SearchApp does not host knowledge bases")
        # cache_size is accepted for compatibility. No ranked window is shared across requests.

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _json(start, status: str, body, extra=None):
        data = json.dumps(body, default=str).encode() if not isinstance(body, bytes) else body
        start(status, [("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(data)))]
              + (extra or []))
        return [data]

    def _err(self, start, code: int, msg: str, ecode: str = None, request_id: str = None):
        status = {400: "400 Bad Request", 401: "401 Unauthorized", 403: "403 Forbidden", 404: "404 Not Found",
                  413: "413 Payload Too Large", 501: "501 Not Implemented"}.get(code, f"{code} Error")
        extra = [("x-ms-request-id", request_id)] if request_id and all(32 < ord(c) < 127 for c in request_id) else []
        return self._json(start, status, {"error": {"code": ecode or str(code), "message": msg}}, extra)

    @staticmethod
    def _rest_item(it: dict) -> dict:
        out = {k: v for k, v in it.items() if not k.startswith("@search.")}
        out["@search.score"] = it["@search.score"]
        if it.get("@search.reranker_score") is not None:
            out["@search.rerankerScore"] = it["@search.reranker_score"]
        if it.get("@search.highlights"):
            out["@search.highlights"] = it["@search.highlights"]
        if it.get("@search.captions"):
            out["@search.captions"] = [c.as_dict() for c in it["@search.captions"]]
        return out

    def _can_write(self, environ) -> bool:
        return self.authorize_write is not None and bool(self.authorize_write(environ))

    # ------------------------------------------------------------------ MCP (knowledge bases)
    def _mcp(self, start, kb_name: str, msg: dict, qsa: Optional[str]):
        from .knowledgebases import KnowledgeBaseRetrievalRequest, KnowledgeRetrievalSemanticIntent
        kb = self.kbs[kb_name]
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:                               # notification (e.g. notifications/initialized)
            start("202 Accepted", [("Content-Length", "0")])
            return [b""]

        def ok(result):
            return self._json(start, "200 OK", {"jsonrpc": "2.0", "id": mid, "result": result})

        if method == "initialize":
            return ok({"protocolVersion": msg.get("params", {}).get("protocolVersion", MCP_PROTOCOL),
                       "capabilities": {"tools": {"listChanged": False}},
                       "serverInfo": {"name": f"fabric-search-kb-{kb_name}", "version": "0.9.0a1"}})
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": [{
                "name": "knowledge_base_retrieve",
                "description": f"Search the '{kb_name}' knowledge base and return grounding passages with references.",
                "inputSchema": {"type": "object", "properties": {
                    "queries": {"type": "array", "items": {"type": "string"},
                                "description": "One or more search queries."}},
                    "required": ["queries"]}}]})
        if method == "tools/call":
            p = msg.get("params") or {}
            if p.get("name") != "knowledge_base_retrieve":
                return self._json(start, "200 OK", {"jsonrpc": "2.0", "id": mid,
                                                    "error": {"code": -32602, "message": "unknown tool"}})
            qs = (p.get("arguments") or {}).get("queries") or []
            if isinstance(qs, str):
                qs = [qs]
            req = KnowledgeBaseRetrievalRequest(intents=[KnowledgeRetrievalSemanticIntent(search=q) for q in qs])
            res = kb.retrieve(req, query_source_authorization=qsa)
            text = res.response[0].content[0].text if res.response else "[]"
            return ok({"content": [{"type": "text", "text": text}], "isError": False})
        return self._json(start, "200 OK", {"jsonrpc": "2.0", "id": mid,
                                            "error": {"code": -32601, "message": f"method {method} not found"}})

    # ------------------------------------------------------------------ WSGI
    def __call__(self, environ, start):
        # All routes can depend on caller authorization, including errors and non-JSON responses.
        def no_store(status, headers, exc_info=None):
            headers = [*headers, ("Cache-Control", "no-store")]
            if exc_info is not None:
                return start(status, headers, exc_info)
            return start(status, headers)

        return self._handle(environ, no_store)

    def _handle(self, environ, start):
        operation = None
        try:
            origin = environ.get("HTTP_ORIGIN")
            if origin and origin.rstrip("/").lower() not in self.allowed_origins:
                return self._err(start, 403, "cross-origin requests are not allowed")
            if self.authorize is not None and not self.authorize(environ):
                return self._err(start, 401, "unauthorized")
            method = environ["REQUEST_METHOD"]
            parts = environ.get("PATH_INFO", "").strip("/").split("/")
            if len(parts) < 2 or not parts[1]:
                return self._err(start, 404, "not found")
            kind, name = parts[:2]
            if kind == "indexes":
                leaf = parts[2:]
                if not leaf and method == "GET":
                    operation = "definition"
                elif leaf == ["docs", "$count"] and method == "GET":
                    operation = "count"
                elif len(leaf) == 2 and leaf[0] == "docs" and method == "GET":
                    operation = "lookup"
                elif len(leaf) == 2 and leaf[0] == "docs" and method == "POST" \
                        and leaf[1] in ("search", "suggest", "autocomplete", "index"):
                    operation = leaf[1]
                else:
                    return self._err(start, 404, "not found")
            elif kind == "knowledgebases" and method == "POST" and len(parts) == 3 \
                    and parts[2] in ("mcp", "retrieve"):
                operation = parts[2]
            else:
                return self._err(start, 404, "not found")
            if self.isolated_trusted:
                qsa = environ.get("HTTP_X_MS_QUERY_SOURCE_AUTHORIZATION")
            else:
                try:
                    principal = self.resolve_principal(environ)
                    if not isinstance(principal, VerifiedPrincipal) or not principal.tenant_id or not principal.subject_id:
                        return self._err(start, 401, "verified principal required")
                    if self.authorize_resource(principal, kind, name, operation) is not True:
                        return self._err(start, 403, "resource access denied")
                except Exception:
                    return self._err(start, 403, "authorization unavailable")
                qsa = principal.query_source_authorization
            body = None
            if method == "POST":
                try:
                    n = int(environ.get("CONTENT_LENGTH") or 0)
                except ValueError:
                    return self._err(start, 400, "bad Content-Length")
                if n < 0 or n > self.max_body_bytes:
                    return self._err(start, 413, f"request body larger than {self.max_body_bytes} bytes")
                body = json.loads(environ["wsgi.input"].read(n) or b"{}")
                if not isinstance(body, dict):
                    return self._err(start, 400, "request body must be a JSON object")
            if len(parts) == 3 and parts[0] == "knowledgebases" and parts[1] in self.kbs:
                require_preview("mcp_endpoint" if operation == "mcp" else "knowledge_base_retrieval",
                                enabled=self._preview_enabled)
                if parts[2] == "mcp" and method == "POST":
                    return self._mcp(start, parts[1], body or {}, qsa)
                if parts[2] == "retrieve" and method == "POST":
                    from .knowledgebases import KnowledgeBaseRetrievalRequest, KnowledgeRetrievalSemanticIntent
                    from .knowledgebases.models import KnowledgeBaseMessage, KnowledgeBaseMessageTextContent
                    req = KnowledgeBaseRetrievalRequest(
                        messages=[KnowledgeBaseMessage(role=m["role"], content=[KnowledgeBaseMessageTextContent(
                            text=c["text"]) for c in m["content"]]) for m in body.get("messages", [])] or None,
                        intents=[KnowledgeRetrievalSemanticIntent(search=i["search"]) for i in body.get("intents", [])]
                        or None)
                    return self._json(start, "200 OK", self.kbs[parts[1]].retrieve(
                        req, query_source_authorization=qsa).as_dict())
            if len(parts) < 2 or parts[0] != "indexes" or parts[1] not in self.engines:
                return self._err(start, 404, "not found")
            client = self._clients[name]
            if len(parts) == 2 and method == "GET":
                if not self._can_write(environ):
                    return self._err(start, 403, "reading the index definition needs write access")
                idx = client._index(client._rt.read_policy({"query_source_authorization": qsa}).cred)
                return self._json(start, "200 OK", idx.to_json())
            if operation == "count":
                data = str(client.get_document_count(query_source_authorization=qsa)).encode()
                start("200 OK", [("Content-Type", "text/plain"), ("Content-Length", str(len(data)))])
                return [data]
            if parts[2:] == ["docs", "search"] and method == "POST":
                if not self.allow_debug:
                    body.pop("debug", None)
                search_text, kw = from_rest_body(body)
                count = kw.get("include_total_count")
                pager = client.search(search_text, query_source_authorization=qsa, **kw)
                resp: Dict[str, Any] = {"value": [self._rest_item(i) for i in pager]}
                if count:
                    resp["@odata.count"] = pager.get_count()
                if (facets := pager.get_facets()) is not None:
                    resp["@search.facets"] = facets
                if (answers := pager.get_answers()) is not None:
                    resp["@search.answers"] = [a.as_dict() for a in answers]
                if kw.get("debug"):
                    resp["@search.debug"] = pager.get_debug_info()
                return self._json(start, "200 OK", resp)
            if parts[2:] in (["docs", "suggest"], ["docs", "autocomplete"]) and method == "POST":
                b = body or {}
                common = dict(use_fuzzy_matching=bool(b.get("fuzzy")), highlight_pre_tag=b.get("highlightPreTag"),
                              highlight_post_tag=b.get("highlightPostTag"), filter=b.get("filter"),
                              search_fields=b["searchFields"].split(",") if b.get("searchFields") else None,
                              top=int(b.get("top") or 5), query_source_authorization=qsa)
                if parts[3] == "suggest":
                    orderby = b.get("orderby")
                    if orderby is not None and not isinstance(orderby, str):
                        raise InvalidOrderBy("orderby must be a comma-separated string")
                    if orderby is not None and isinstance(client._rt.engine, EndpointEngine):
                        raise InvalidOrderBy("suggestion ordering requires a locally bound index schema")
                    vals = client.suggest(b["search"], b["suggesterName"],
                                          order_by=orderby.split(",") if orderby is not None else None,
                                          select=b["select"].split(",") if b.get("select") else None, **common)
                else:
                    vals = client.autocomplete(b["search"], b["suggesterName"], mode=b.get("autocompleteMode"), **common)
                    vals = [{"text": v["text"], "queryPlusText": v["query_plus_text"]} for v in vals]
                return self._json(start, "200 OK", {"value": vals})
            if len(parts) == 4 and parts[2] == "docs" and method == "GET":
                q = parse_qs(environ.get("QUERY_STRING", ""))
                sel = q.get("$select", [""])[0].split(",") if q.get("$select") else None
                try:
                    doc = client.get_document(parts[3], selected_fields=[s for s in sel if s] if sel else None,
                                              query_source_authorization=qsa)
                except ResourceNotFoundError:
                    return self._err(start, 404, "document not found")
                return self._json(start, "200 OK", doc)
            if parts[2:] == ["docs", "index"] and method == "POST":
                if not self._can_write(environ):
                    return self._err(start, 403, "writes need authorize_write= on the server")
                if client._rt.require_delegated:
                    return self._err(start, 403, "writes are not available on a delegated search app")
                res = client._write(body.get("value", []))
                return self._json(start, "200 OK", {"value": [{"key": r.key, "status": r.succeeded,
                                                               "statusCode": r.status_code,
                                                               "errorMessage": r.error_message} for r in res]})
            return self._err(start, 404, "not found")
        except PreviewFeatureNotAvailable as e:
            return self._err(start, 501, str(e), "FeatureNotAvailable")
        except HttpResponseError as e:
            code = e.status_code or 502
            return self._err(start, code, str(e) if self.isolated_trusted else "backend request failed",
                             e.error_code if self.isolated_trusted else None, e.request_id)
        except (ValueError, TypeError, KeyError) as e:
            if isinstance(e, InvalidOrderBy) and not self.isolated_trusted and operation in ("search", "suggest"):
                return self._err(start, 400, "invalid order_by")
            return self._err(start, 400, str(e))
        except Exception:
            return self._err(start, 500, "request failed")
