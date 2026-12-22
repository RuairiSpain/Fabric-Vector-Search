"""Knowledge sources that are not an index: SharePoint through Microsoft Graph, and your web search function."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

GRAPH_SEARCH = "https://graph.microsoft.com/v1.0/search/query"
GRAPH_SCOPE = "https://graph.microsoft.com/.default"


def sharepoint_search(http, user_credential, query: str, params, top: int = 10) -> List[Dict[str, Any]]:
    """Microsoft Graph search (driveItem / listItem) with the user's delegated token."""
    from ..identity import auth_headers
    if user_credential is None:
        raise ValueError("SharePoint sources search as the user: give user_assertion= to retrieve() and on_behalf_of= to "
                         "the KnowledgeBaseClient")
    q = query + (f" {params.filter_expression}" if params.filter_expression else "")
    req = {"entityTypes": params.entity_types or ["driveItem", "listItem"], "query": {"queryString": q},
           "from": 0, "size": int(top)}
    if params.resource_metadata:
        req["fields"] = list(params.resource_metadata)
    r = http.send("POST", GRAPH_SEARCH, auth_headers(user_credential, GRAPH_SCOPE), json_body={"requests": [req]}).json()
    out = []
    for cont in (r.get("value") or [{}])[0].get("hitsContainers", []):
        for h in cont.get("hits", []):
            res = h.get("resource") or {}
            out.append({"id": h.get("hitId"), "rank": h.get("rank"), "title": res.get("name") or res.get("title"),
                        "url": res.get("webUrl"), "snippet": h.get("summary"),
                        **{k: (res.get("listItem") or {}).get("fields", {}).get(k) for k in (params.resource_metadata or [])}})
    return out


def web_search(fn: Optional[Callable], query: str, params, top: int = 10) -> List[Dict[str, Any]]:
    if fn is None:
        raise ValueError("web knowledge sources need web_search=fn on the KnowledgeBaseClient "
                         "(fn(query, top) -> [{'url', 'title', 'content'}])")
    allowed = [d.lower() for d in (params.allowed_domains or [])]
    blocked = [d.lower() for d in (params.blocked_domains or [])]
    out = []
    for item in fn(query, top) or []:
        host = (urlsplit(item.get("url", "")).hostname or "").lower()
        if allowed and not any(host == d or host.endswith("." + d) for d in allowed):
            continue
        if any(host == d or host.endswith("." + d) for d in blocked):
            continue
        out.append(item)
    return out[:top]
