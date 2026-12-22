"""Tier 4 security: document-level permission trimming, sensitivity labels, Eventhouse RLS.

Permission trimming (AI Search `permission_filter` fields + query_source_authorization):
  1. The caller passes the end user's token (query_source_authorization=...).
  2. The SDK resolves the user's object id and *all* (transitive) group ids with Microsoft
     Graph, using an on-behalf-of token - Graph validates the token, the SDK never trusts an
     unverified JWT. Search clients resolve membership on each new read.
  3. A trimming predicate is ANDed into every leg of the query (vector, text, facets, count):
     a document is visible when any permission field holds one of the user's ids, or 'all'.
  4. With on_behalf_of configured, the query itself also runs as the user, so Eventhouse
     row-level security policies apply on top (defence in depth).
No token on an index with permission fields => only documents marked 'all' are visible.
Elevated read (all documents) needs both
fabric_allow_elevated_read=True on the client and x_ms_enable_elevated_read=True per call.

Sensitivity labels: an index can name a label field (fabric_sensitivity_label_field). A label
policy (FabricSensitivityLabel: label id -> principals allowed) is stored in the registry;
documents whose label the user may not read are trimmed. Documents with no label are visible
unless the index sets fabric_sensitivity_label_unlabeled="deny" (fail closed: use it when every
document should carry a label and a missing one means the labelling step failed).
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .._query import odata as _odata
from ..exceptions import ClientAuthenticationError

GRAPH_SCOPE = "https://graph.microsoft.com/.default"
GRAPH = "https://graph.microsoft.com/v1.0"
_GUID = re.compile(r"^[0-9a-fA-F-]{36}$")


class IdentityResolver:
    """token -> (object id, group ids). Graph calls: GET /me, POST /me/getMemberObjects."""

    def __init__(self, http, on_behalf_of=None, ttl: float = 300.0,
                 override: Optional[Callable[[str], Tuple[str, Sequence[str]]]] = None):
        self.http, self.obo, self.ttl, self.override = http, on_behalf_of, ttl, override
        self._cache: Dict[str, Tuple[float, Tuple[str, Tuple[str, ...]]]] = {}
        self._lock = threading.Lock()

    def resolve(self, user_token: str) -> Tuple[str, Tuple[str, ...]]:
        k = hashlib.sha256(user_token.encode()).hexdigest()
        with self._lock:
            hit = self._cache.get(k)
            if hit and hit[0] > time.time():
                return hit[1]
        if self.override is not None:
            oid, groups = self.override(user_token)
        else:
            if self.obo is None:
                raise ClientAuthenticationError("permission trimming needs on_behalf_of= on the client (to call "
                                                "Microsoft Graph as the user) or fabric_identity_resolver=")
            from ..identity import auth_headers
            cred = self.obo.credential_for(user_token)
            h = auth_headers(cred, GRAPH_SCOPE)
            oid = self.http.send("GET", f"{GRAPH}/me?$select=id", h).json()["id"]
            groups = self.http.send("POST", f"{GRAPH}/me/getMemberObjects", h,
                                    json_body={"securityEnabledOnly": False}).json().get("value", [])
        ids = (str(oid),) + tuple(str(g) for g in groups)
        for i in ids:
            if not _GUID.match(i):
                raise ClientAuthenticationError(f"unexpected principal id {i!r}")
        res = (str(oid), tuple(str(g) for g in groups))
        if self.ttl > 0:
            with self._lock:
                self._cache[k] = (time.time() + self.ttl, res)
                if len(self._cache) > 10000:
                    self._cache.clear()
        return res


def permission_node(index, principals: Optional[Sequence[str]], rbac_scopes: Optional[Sequence[str]] = None
                    ) -> Optional[_odata.Node]:
    pf = index.permission_fields()
    if not pf:
        return None
    fields = tuple(pf.get("userIds", []) + pf.get("groupIds", []))
    ids = tuple(principals or ())
    node = _odata.Principals(fields, ids) if fields else None
    if pf.get("rbacScope"):
        rb = _odata.Principals(tuple(pf["rbacScope"]), tuple(rbac_scopes or ()))
        node = rb if node is None else _odata.Or(node, rb)
    return node


def label_node(index, labels: Sequence, principals: Optional[Sequence[str]]) -> Optional[_odata.Node]:
    lf = getattr(index, "fabric_sensitivity_label_field", None)
    if not lf:
        return None
    mine = set(principals or ()) | {"all"}
    allowed = [l.label_id for l in labels if mine & set(l.allowed_principals or [])]
    path = _odata.Path(tuple(lf.split("/")))
    if getattr(index, "fabric_sensitivity_label_unlabeled", None) == "deny":
        return _odata.In(path, tuple(allowed)) if allowed else _odata.Const(False)
    return _odata.Or(_odata.Cmp(path, "eq", None), _odata.In(path, tuple(allowed))) if allowed else \
        _odata.Cmp(path, "eq", None)


def rls_commands(index, function_name: Optional[str] = None) -> List[str]:
    """Eventhouse row-level security on the userIds permission field (server-side enforcement
    for queries that run as the user, e.g. through on_behalf_of). Group trimming stays in the
    SDK because KQL cannot test a caller's membership against a per-row group list."""
    from .._engines.kql import q
    pf = index.permission_fields()
    users = pf.get("userIds", [])
    if not users:
        raise ValueError("row-level security needs a field with permission_filter='userIds'")
    fn = function_name or f"FvsRls_{index.table}"
    T = q(index.table)
    conds = " or ".join(f"set_has_element(todynamic({q(u)}), fvs_oid) or set_has_element(todynamic({q(u)}), 'all')"
                        for u in users)
    body = (f"{{ let fvs_oid = tostring(current_principal_details()['ObjectId']); "
            f"{T} | where {conds} }}")
    return [f".create-or-alter function with (docstring = 'fabric-search permission trimming') {q(fn)}() {body}",
            f".alter table {T} policy row_level_security enable \"{fn}\""]
