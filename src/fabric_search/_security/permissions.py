"""Who is reading, which documents they may see, and Eventhouse row-level security.

A search call names the reader in one of four ways:
  (nothing)        the client's own identity (managed identity, agent identity, service principal).
  user_id=         the client's identity runs the query and the SDK keeps the documents that this user
                   may see. The application must have verified the user id.
  user_token=      an Eventhouse token of the user, already obtained by the application (on-behalf-of).
                   The query runs as the user, so Eventhouse permissions and row-level security apply.
  user_assertion=  the user's token for your own API; on_behalf_of= on the client exchanges it.

Permission fields (permission_filter="userIds" or "groupIds") and sensitivity labels add a condition to
every part of the query (vectors, text, facets, counts, suggestions). A document is visible when a
permission field holds the user's id, one of their group ids, or 'all'. With no reader named, only
documents marked 'all' are visible. elevated_read=True returns everything; it needs
allow_elevated_read=True on the client.

Sensitivity labels: SearchIndex.sensitivity_label_field names the field with a document's label. Each
SensitivityLabel lists the users and groups that may read it. Documents without a label are visible
unless unlabeled_documents="deny".
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .._query import odata as _odata
from ..exceptions import ClientAuthenticationError, HttpResponseError

GRAPH_SCOPE = "https://graph.microsoft.com/.default"
GRAPH = "https://graph.microsoft.com/v1.0"
_GUID = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
USER_ARGUMENTS = ("user_token", "user_assertion", "user_id")
MAX_KNOWN_GROUPS = 2000


@dataclass(frozen=True)
class ReadPolicy:
    """The reader of one request."""
    kind: Optional[str] = None                      # one of USER_ARGUMENTS, or None for the client itself
    user: Optional[str] = field(default=None, repr=False)
    groups: Optional[Tuple[str, ...]] = field(default=None, repr=False)
    cred: Any = field(default=None, repr=False)     # sends the query; None = the client's credential
    elevated: bool = False
    security: Any = field(default=None, repr=False)
    protected: bool = False


def check_principals(ids) -> List[str]:
    if isinstance(ids, str):
        raise ValueError("group_ids must be a list of Microsoft Entra object ids")
    out = [str(i) for i in ids]
    if any(not _GUID.fullmatch(i) for i in out):
        raise ClientAuthenticationError("user and group ids must be Microsoft Entra object ids", status_code=403)
    return out


def check_identity(kind: str, value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ClientAuthenticationError(f"{kind}= was given without a value; the search was not run",
                                        status_code=403)
    value = value.strip()
    if kind == "user_id":
        return check_principals([value])[0]
    if value.lower().startswith("bearer "):
        value = value[7:].strip()
    if not value or any(c.isspace() or not c.isprintable() for c in value):
        raise ClientAuthenticationError(f"{kind}= is not a valid token", status_code=403)
    return value


class IdentityResolver:
    """Object id and group ids of the reader.

    override: fn(value of user_id / user_token / user_assertion) -> (object id, group ids), for
    applications that already know the user's groups."""

    def __init__(self, http, on_behalf_of=None, credential=None, ttl: float = 300.0,
                 override: Optional[Callable[[str], Tuple[str, Sequence[str]]]] = None):
        self.http, self.obo, self.cred, self.ttl, self.override = http, on_behalf_of, credential, ttl, override
        self._cache: Dict[Any, Tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def _cached(self, key, load):
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] > time.time():
                return hit[1]
        value = load()
        if self.ttl > 0:
            with self._lock:
                if len(self._cache) > 10_000:
                    self._cache.clear()
                self._cache[key] = (time.time() + self.ttl, value)
        return value

    def principals(self, policy: ReadPolicy, need_groups: bool, engine, index, labels=()) -> Tuple[str, ...]:
        """(object id, group ids...) of the user named in this request."""
        kind, user = policy.kind, policy.user
        if policy.groups is not None:
            return (user,) + policy.groups
        if kind == "user_id" and self.override is None and not need_groups:
            return (user,)

        def load():
            if self.override is not None:
                oid, groups = self.override(user)
            elif kind == "user_assertion":
                oid, groups = self._graph(self.obo.credential_for(user), "me")
            elif kind == "user_id":
                oid, groups = self._graph(self.cred, f"users/{user}")
            else:
                oid, groups = self._eventhouse(policy, need_groups, engine, index, labels)
            oid, groups = check_principals([oid])[0], check_principals(groups)
            if kind == "user_id" and oid.lower() != user.lower():
                raise ClientAuthenticationError("identity_resolver returned another user", status_code=403)
            return (oid, *groups)

        # The digest keeps tokens out of the cache keys.
        return self._cached((kind, hashlib.sha256(user.encode()).hexdigest(), index.name, bool(need_groups)), load)

    def _graph(self, cred, who: str):
        from ..identity import auth_headers
        if not callable(getattr(cred, "token", None)):
            raise ClientAuthenticationError("looking up a user's groups needs a token credential, group_ids= or "
                                            "identity_resolver=", status_code=403)
        h = auth_headers(cred, GRAPH_SCOPE)
        try:
            oid = self.http.send("GET", f"{GRAPH}/{who}?$select=id", h).json()["id"]
            groups = self.http.send("POST", f"{GRAPH}/{who}/getMemberObjects", h,
                                    json_body={"securityEnabledOnly": False}).json().get("value", [])
        except HttpResponseError as e:
            raise ClientAuthenticationError(
                "Microsoft Graph refused the group lookup. Give the client's identity the permissions User.Read.All "
                "and GroupMember.Read.All, or pass group_ids= or identity_resolver=",
                status_code=403) from e
        return oid, groups

    @staticmethod
    def _eventhouse(policy, need_groups, engine, index, labels):
        """Ask the database who the user is, with the user's token, so that no unverified token is read."""
        if not hasattr(engine, "current_principal"):
            raise ClientAuthenticationError("user_token= needs an Eventhouse or identity_resolver=", status_code=403)
        me = engine.current_principal(policy.cred)
        groups = []
        if need_groups:
            groups = engine.member_of(engine.known_groups(index, labels), me["tenant"], policy.cred)
        return me["object_id"], groups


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
    lf = index.sensitivity_label_field
    if not lf:
        return None
    mine = set(principals or ()) | {"all"}
    allowed = [l.label_id for l in labels if mine & set(l.allowed_principals or [])]
    path = _odata.Path(tuple(lf.split("/")))
    if index.unlabeled_documents == "deny":
        return _odata.In(path, tuple(allowed)) if allowed else _odata.Const(False)
    return _odata.Or(_odata.Cmp(path, "eq", None), _odata.In(path, tuple(allowed))) if allowed else \
        _odata.Cmp(path, "eq", None)


# ------------------------------------------------------------------ Eventhouse row-level security
def rls_functions(table: str) -> Tuple[str, str]:
    """(function that filters the document table, function that closes the index tables)."""
    return f"FvsRls_{table}", f"FvsRlsIndex_{table}"


def rls_policy_command(table: str, function: str) -> str:
    from .._engines.kql import q, s
    return f".alter table {q(table)} policy row_level_security enable {s(f'{q(function)}({_lit(table)})')}"


def _lit(value: str) -> str:
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def rls_commands(index, full_access_ids: Sequence[str], groups: Sequence[str] = (), tenant_id: Optional[str] = None,
                 labels: Sequence = (), index_tables: Sequence[str] = ()) -> List[str]:
    """Commands that make Eventhouse itself enforce the permission fields and sensitivity labels.

    full_access_ids: object ids of the applications that index, or search on behalf of users with user_id=.
    They see every row; everybody else, database admins included, sees only the rows they may read.
    groups: every group id that documents or labels use. KQL can only test membership of groups that are
    written in the policy, so documents of a group that is added later stay hidden until the commands run again.
    index_tables: vector index tables. They hold ids and vectors, so only full_access_ids can read them; a
    query that runs as a user scans the document table, which this policy filters."""
    from .._engines.kql import q
    pf = index.permission_fields()
    lf = index.sensitivity_label_field
    if pf.get("rbacScope"):
        raise ValueError("Eventhouse cannot enforce rbacScope permission fields")
    access = pf.get("userIds", []) + pf.get("groupIds", [])
    if not access and not lf:
        raise ValueError("row-level security needs permission fields or a sensitivity label field on the index")
    full = check_principals(full_access_ids)
    if not full:
        raise ValueError("full_access_ids needs at least the identity that writes the documents")
    named = list(dict.fromkeys([*groups, *(p for l in labels for p in (l.allowed_principals or []) if p != "all")]))
    named = check_principals(named)
    if len(named) > MAX_KNOWN_GROUPS:
        raise ValueError(f"row-level security supports at most {MAX_KNOWN_GROUPS} different groups")
    if named and not (tenant_id and _GUID.fullmatch(tenant_id)):
        raise ValueError("tenant_id is needed to check group membership")
    me = "let fvs_me = tostring(current_principal_details()['ObjectId']); "
    is_full = f"fvs_me in ({', '.join(_lit(i) for i in full)})"
    members = "".join(f", iff(current_principal_is_member_of('aadgroup={g};{tenant_id}'), dynamic(['{g}']), dynamic([]))"
                      for g in named)
    body = (f"{me}let fvs_ids = array_concat(pack_array('all', iff(isempty(fvs_me), 'all', fvs_me)){members}, "
            "dynamic([])); ")
    conds = []
    if access:
        conds.append("(" + " or ".join(f"array_length(set_intersect(todynamic({q(c)}), fvs_ids)) > 0"
                                       for c in access) + ")")
    if lf:
        if "/" in lf:
            raise ValueError("row-level security needs a top-level sensitivity label field")
        allowed = "".join(
            f", iff(array_length(set_intersect(fvs_ids, dynamic([{', '.join(_lit(p) for p in l.allowed_principals)}])))"
            f" > 0, pack_array({_lit(l.label_id)}), dynamic([]))" for l in labels if l.allowed_principals)
        body += f"let fvs_labels = array_concat(dynamic([]){allowed}, dynamic([])); "
        known = f"tostring({q(lf)}) in (fvs_labels)"
        conds.append(known if index.unlabeled_documents == "deny" else f"(isempty({q(lf)}) or {known})")
    docs_fn, index_fn = rls_functions(index.table)
    doc = "docstring = 'fabric-search row-level security'"
    out = [f".create-or-alter function with ({doc}) {q(docs_fn)}(fvs_table:string) {{ {body}"
           f"table(fvs_table) | where {is_full} or ({' and '.join(conds)}) }}",
           f".create-or-alter function with ({doc}) {q(index_fn)}(fvs_table:string) {{ {me}"
           f"table(fvs_table) | where {is_full} }}"]
    out += [rls_policy_command(t, index_fn) for t in index_tables]      # close the vectors first
    out.append(rls_policy_command(index.table, docs_fn))
    return out
