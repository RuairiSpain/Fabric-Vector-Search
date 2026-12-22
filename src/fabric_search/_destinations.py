"""Outbound destination policy for SDK-owned transports."""
from __future__ import annotations

import re
from urllib.parse import urlsplit

_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOST = re.compile(rf"{_LABEL}(?:\.{_LABEL})*", re.ASCII)
_KUSTO = (".kusto.fabric.microsoft.com", ".kusto.windows.net", ".kusto.azuresynapse.net",
          ".kusto.usgovcloudapi.net", ".kusto.chinacloudapi.cn")
_KUSTO_SOVEREIGN = (".kusto.usgovcloudapi.net", ".kusto.chinacloudapi.cn")
_KUSTO_TRUSTED: dict[str, bool] = {}
ONELAKE = "https://onelake.dfs.fabric.microsoft.com"
STORAGE_SCOPE = "https://storage.azure.com/.default"
KV_SCOPE = "https://vault.azure.net/.default"
_DEFAULT = "/.default"


def scope_for(resource):
    if not isinstance(resource, str) or not resource or any(ch.isspace() for ch in resource):
        raise ValueError("invalid token audience")
    return resource if resource.endswith(_DEFAULT) else resource.rstrip("/") + _DEFAULT


def https_destination(url, *, origin_only=False):
    if not isinstance(url, str) or "\\" in url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("invalid outbound HTTPS destination")
    u = urlsplit(url)
    host = u.hostname or ""
    if (u.scheme != "https" or not _HOST.fullmatch(host) or u.username is not None or u.password is not None
            or u.netloc.lower() not in (host, f"{host}:443") or "#" in url
            or (origin_only and (u.path not in ("", "/") or "?" in url))):
        raise ValueError("outbound destination must be HTTPS on port 443 with no user info or fragment")
    return u, f"https://{host}"


def trust_kusto_hosts(*hosts, allow_generic_audience=False):
    """Register exact Kusto hostnames from independent, trusted operator configuration."""
    names = []
    for host in hosts:
        name = host.lower() if isinstance(host, str) else ""
        if not _HOST.fullmatch(name):
            raise ValueError("trusted Kusto host must be a DNS name without port or path")
        if allow_generic_audience is True and name.endswith(_KUSTO_SOVEREIGN):
            raise ValueError("sovereign Kusto hosts require a cluster-scoped audience")
        names.append(name)
    _KUSTO_TRUSTED.update((name, allow_generic_audience is True) for name in names)


def is_kusto_endpoint(url):
    # Route malformed Kusto-looking URLs to strict validation, not hosted Search mode.
    host = (urlsplit(url).hostname or "").rstrip(".")
    return host.endswith(_KUSTO) or host in _KUSTO_TRUSTED


def approved_kusto_hosts():
    return tuple(_KUSTO_TRUSTED)


def check_kusto_endpoint(url):
    """The origin of an Eventhouse URL. Raises unless the host was approved with trust_kusto_hosts()."""
    u, origin = https_destination(url, origin_only=True)
    if u.hostname not in _KUSTO_TRUSTED:
        raise ValueError("Eventhouse host must be explicitly approved with trust_kusto_hosts() in operator code")
    return origin


def kusto_audience(url, audience, default_scope):
    origin = check_kusto_endpoint(url)
    if audience is None:
        if origin + _DEFAULT == default_scope:
            raise ValueError("the generic Kusto audience must be requested explicitly")
        return origin + _DEFAULT
    scope = scope_for(audience)
    _, resource = https_destination(scope[:-len(_DEFAULT)], origin_only=True)
    if resource + _DEFAULT == default_scope:
        if not _KUSTO_TRUSTED[urlsplit(origin).hostname]:
            raise ValueError("the generic Kusto audience is not enabled for this approved host")
        return default_scope
    if origin != resource:
        raise ValueError("Kusto audience must match the approved cluster origin")
    return origin + _DEFAULT


def storage_origin(url, kind):
    u, origin = https_destination(url, origin_only=True)
    suffix = {"azureblob": "blob", "adlsgen2": "dfs"}.get(kind)
    if ((kind == "onelake" and origin == ONELAKE)
            or suffix and re.fullmatch(rf"[a-z0-9]{{3,24}}\.{suffix}\.core\.windows\.net", u.hostname)):
        return origin
    raise ValueError("storage destination is not the approved OneLake or public Azure Storage endpoint type")


def vault_origin(url):
    u, origin = https_destination(url, origin_only=True)
    if not re.fullmatch(rf"{_LABEL}\.vault\.azure\.net", u.hostname):
        raise ValueError("Key Vault endpoint must be a public Azure vault; use a trusted key wrapper otherwise")
    return origin


def _approved_destinations(config, *, purpose, service_audiences=()):
    """Copy operator policy. An exact origin can approve one explicit token audience or no token."""
    result = {}
    for url, resource in (config or {}).items():
        _, origin = https_destination(url, origin_only=True)
        scope = scope_for(resource) if resource is not None else None
        if origin in result and scope != result[origin]:
            raise ValueError(f"conflicting {purpose} destinations")
        if scope is not None:
            audience = scope[:-len(_DEFAULT)]
            application = re.fullmatch(r"(?:api://[a-zA-Z0-9][a-zA-Z0-9./_-]*|"
                                       r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})", audience)
            if audience != origin and audience not in service_audiences and not application:
                raise ValueError(f"unsupported {purpose} token audience")
        result[origin] = scope
    return result


def _approved_target(url, resource, approved, purpose):
    _, origin = https_destination(url)
    scope = scope_for(resource) if resource is not None else None
    if origin not in approved or approved[origin] != scope:
        raise ValueError(f"{purpose} origin and audience must be approved in operator code")
    return scope


def skill_destinations(config):
    return _approved_destinations(config, purpose="custom skill")


def skill_target(url, resource, approved):
    return _approved_target(url, resource, approved, "custom skill")


AML_AUDIENCE = "https://ml.azure.com"


def vectorizer_destinations(config):
    return _approved_destinations(config, purpose="vectorizer", service_audiences=(AML_AUDIENCE,))


def vectorizer_target(url, resource, approved):
    return _approved_target(url, resource, approved, "vectorizer")


def custom_headers(headers, *, has_token):
    headers = dict(headers or {})
    prohibited = {"host", "content-length", "transfer-encoding", "connection",
                  "proxy-authorization", "upgrade", "expect"}
    if has_token:
        prohibited.add("authorization")
    if any(not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name) or name.lower() in prohibited
           for name in headers):
        raise ValueError("custom HTTP transport or conflicting authorization headers are not allowed")
    return headers
