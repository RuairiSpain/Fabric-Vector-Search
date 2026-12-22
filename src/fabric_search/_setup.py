"""Indexes over existing tables from a few options, alias files and FVS_* environment variables.

SearchIndexClient.create_index_from_table() and the from_alias() / from_environment() constructors use this
module. Precedence of settings, lowest to highest:
  DEFAULT_OPTIONS < FVS_* variables < _defaults of the alias file < the alias < FVS_<ALIAS>_* variables < arguments
FVS_EVENTHOUSE, FVS_DATABASE, FVS_WORKSPACE and FVS_LAKEHOUSE also beat the alias file."""
from __future__ import annotations

import copy
import difflib
import json
import logging
import os
import re
import warnings
from typing import Any, Dict, List, Optional, Sequence

from ._ingest.where import check_where

_log = logging.getLogger(__name__)

# Every option, with its default. Keep the docs table (docs/search/09-configuration.md) in sync: a test checks it.
DEFAULT_OPTIONS: Dict[str, Any] = {
    "source": {
        "type": "lakehouse",           # "lakehouse" (Delta table) | "eventhouse" (KQL table)
        "workspace": None,             # Lakehouse: workspace id or name; default = the notebook's workspace
        "lakehouse": None,             # Lakehouse: lakehouse id or name; default = the notebook's default lakehouse
        "delete_column": None,         # soft-delete flag column: rows with delete_marker are left out
        "delete_marker": "true",
        "where": None,                 # Eventhouse only: KQL predicate to index a subset
    },
    "target": {
        "eventhouse": None,            # Eventhouse query URI (or env FVS_EVENTHOUSE)
        "database": None,              # KQL database (or env FVS_DATABASE)
        "index_name": None,            # default: "<table>_search" (or "<table>_<index_suffix>_search")
        "index_suffix": None,          # second index on the same table, e.g. "summary" -> "<table>_summary_search"
    },
    "embedding": {
        "endpoint": None,              # Azure OpenAI / Foundry endpoint (or env FVS_AOAI_ENDPOINT)
        "deployment": "text-embedding-3-small",
        "model": None,                 # default: same as deployment
        "dimensions": 1536,
        "reuse_unchanged": True,       # reuse stored vectors for unchanged text (rebuilds embed only what changed)
    },
    "chunking": {
        "enabled": True,               # split long text into chunks; results are chunks with the parent key
        "max_chars": 2000,
        "overlap": 200,
    },
    "vector": {
        "metric": "cosine",            # cosine (vectors normalised) | euclidean | dotProduct
        "build_effort": "balanced",    # fast | balanced | accurate
        "search_effort": "balanced",
        "k": 50,                       # nearest neighbours fetched before fusion / reranking
    },
    "search": {
        "mode": "hybrid",              # hybrid | vector | keyword
        "top": 10,
        "semantic": True,              # rerank the top results (0-4 reranker score)
        "select": None,                # default: every non-vector field
        "group_chunks": True,          # chunked tables: one result per source row (its best chunk)
    },
    "reranker": {
        "kind": "feature",             # feature | onnxCrossEncoder | azureOpenAIChat | webApi
        "window": 50,
        "cache_size": 50000,
        "model_path": None,            # onnxCrossEncoder
        "tokenizer_path": None,        # onnxCrossEncoder
        "deployment": None,            # azureOpenAIChat (endpoint = embedding.endpoint unless "endpoint" set)
        "endpoint": None,
        "url": None,                   # webApi
    },
    "auth": {
        "mode": "auto",                # auto | notebook | managed_identity | service_principal | default
        "client_id": None,             # user-assigned managed identity or service principal
        "tenant_id": None,
        "client_secret_env": None,     # NAME of the env var holding the secret (never the secret itself)
        "certificate_path": None,
    },
    "types": {},                       # column -> Edm type override, e.g. {"published_at": "Edm.DateTimeOffset"}
}

_ENUMS = {
    ("source", "type"): ("lakehouse", "eventhouse"),
    ("vector", "metric"): ("cosine", "euclidean", "dotProduct"),
    ("vector", "build_effort"): ("fast", "balanced", "accurate"),
    ("vector", "search_effort"): ("fast", "balanced", "accurate"),
    ("search", "mode"): ("hybrid", "vector", "keyword"),
    ("reranker", "kind"): ("feature", "onnxCrossEncoder", "azureOpenAIChat", "webApi"),
    ("auth", "mode"): ("auto", "notebook", "managed_identity", "service_principal", "default"),
}
_EDM = ("Edm.String", "Edm.Int32", "Edm.Int64", "Edm.Double", "Edm.Boolean", "Edm.DateTimeOffset",
        "Collection(Edm.String)")


# ============================================================================ options
def strip_json_comments(text: str) -> str:
    """JSONC -> JSON: removes // line comments, /* block */ comments and trailing commas, leaving
    string contents (URLs such as "https://...") untouched."""
    out, i, n = [], 0, len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1]); i += 2; continue
            if c == '"':
                in_str = False
            i += 1
        elif c == '"':
            in_str = True; out.append(c); i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                raise ValueError("unterminated /* comment */")
            out.append(" "); i = j + 2
        else:
            out.append(c); i += 1
    res = "".join(out)
    # trailing commas before } or ] (outside strings: strings were copied verbatim, re-scan safely)
    out2, in_str, i = [], False, 0
    while i < len(res):
        c = res[i]
        if in_str:
            out2.append(c)
            if c == "\\" and i + 1 < len(res):
                out2.append(res[i + 1]); i += 2; continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True; out2.append(c)
        elif c == ",":
            j = i + 1
            while j < len(res) and res[j] in " \t\r\n":
                j += 1
            if j < len(res) and res[j] in "}]":
                i += 1; continue
            out2.append(c)
        else:
            out2.append(c)
        i += 1
    return "".join(out2)


def _load(options) -> Dict[str, Any]:
    if options is None or options == "":
        return {}
    if isinstance(options, dict):
        return copy.deepcopy(options)
    if isinstance(options, str):
        s = options.strip()
        if not s.startswith("{") and s.endswith((".json", ".jsonc")) and os.path.exists(s):
            with open(s, encoding="utf-8") as fh:
                s = fh.read()
        try:
            d = json.loads(strip_json_comments(s))
        except json.JSONDecodeError as e:
            raise ValueError(f"options is not valid JSON: {e}") from e
        if not isinstance(d, dict):
            raise ValueError("options JSON must be an object")
        return d
    raise TypeError("options must be a JSON string, a dict or a path to a .json file")


def _merge(base: Dict[str, Any], over: Dict[str, Any], path: str = "") -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        where = f"{path}{k}"
        if k not in base:
            hint = difflib.get_close_matches(k, list(base), n=1)
            raise ValueError(f"unknown option '{where}'" + (f"; did you mean '{path}{hint[0]}'?" if hint else
                                                             f"; valid here: {sorted(base)}"))
        if isinstance(base[k], dict) and base[k] and not isinstance(v, dict):
            raise ValueError(f"option '{where}' must be an object")
        out[k] = _merge(base[k], v, where + ".") if isinstance(base[k], dict) and base[k] else copy.deepcopy(v)
    return out


def resolve_options(options=None) -> Dict[str, Any]:
    """DEFAULT_OPTIONS with options (JSON string, dict or .json path) merged in and validated."""
    o = _merge(DEFAULT_OPTIONS, _load(options))
    for (sec, key), allowed in _ENUMS.items():
        if o[sec][key] not in allowed:
            raise ValueError(f"option '{sec}.{key}' must be one of {list(allowed)}, got {o[sec][key]!r}")
    for col, t in o["types"].items():
        if t not in _EDM:
            raise ValueError(f"types.{col}: {t!r} is not one of {list(_EDM)}")
    c = o["chunking"]
    if c["enabled"] and not (0 <= int(c["overlap"]) < int(c["max_chars"])):
        raise ValueError("chunking.overlap must be >= 0 and smaller than chunking.max_chars")
    if int(o["embedding"]["dimensions"]) <= 0 or int(o["vector"]["k"]) <= 0 or int(o["search"]["top"]) <= 0:
        raise ValueError("embedding.dimensions, vector.k and search.top must be positive")
    return o


def _credential_for(auth: Dict[str, Any]):
    from . import identity as C
    mode = auth["mode"]
    if mode == "auto":
        mode = "notebook" if _notebook_context() else "default"
    if mode == "notebook":
        return C.FabricNotebookCredential()
    if mode == "managed_identity":
        return C.managed_identity(auth["client_id"])
    if mode == "service_principal":
        secret = os.environ.get(auth["client_secret_env"]) if auth["client_secret_env"] else None
        if not (auth["tenant_id"] and auth["client_id"] and (secret or auth["certificate_path"])):
            raise ValueError("auth.mode=service_principal needs tenant_id, client_id and client_secret_env "
                             "(name of an env var) or certificate_path")
        return C.service_principal(auth["tenant_id"], auth["client_id"], client_secret=secret,
                                   certificate_path=auth["certificate_path"])
    return C.default_credential()


# ============================================================================ environment variables
ENV_FILE_ENV = "FVS_ENV_FILE"
ENV_NAME_ENV = "FVS_ENV"
# variable -> (option path, type); AZURE_* names are fallbacks used by azure-identity too
ENV_OPTIONS: Dict[str, Any] = {
    "FVS_EVENTHOUSE": (("target", "eventhouse"), str),
    "FVS_DATABASE": (("target", "database"), str),
    "FVS_INDEX_SUFFIX": (("target", "index_suffix"), str),
    "FVS_WORKSPACE": (("source", "workspace"), str),
    "FVS_LAKEHOUSE": (("source", "lakehouse"), str),
    "FVS_AOAI_ENDPOINT": (("embedding", "endpoint"), str),
    "FVS_EMBEDDING_DEPLOYMENT": (("embedding", "deployment"), str),
    "FVS_EMBEDDING_MODEL": (("embedding", "model"), str),
    "FVS_EMBEDDING_DIMENSIONS": (("embedding", "dimensions"), int),
    "FVS_BUILD_EFFORT": (("vector", "build_effort"), str),
    "FVS_SEARCH_EFFORT": (("vector", "search_effort"), str),
    "FVS_RERANKER_KIND": (("reranker", "kind"), str),
    "FVS_RERANKER_DEPLOYMENT": (("reranker", "deployment"), str),
    "FVS_RERANKER_ENDPOINT": (("reranker", "endpoint"), str),
    "FVS_RERANKER_MODEL_PATH": (("reranker", "model_path"), str),
    "FVS_RERANKER_TOKENIZER_PATH": (("reranker", "tokenizer_path"), str),
    "FVS_RERANKER_URL": (("reranker", "url"), str),
    "FVS_AUTH_MODE": (("auth", "mode"), str),
    "FVS_CLIENT_ID": (("auth", "client_id"), str),
    "FVS_TENANT_ID": (("auth", "tenant_id"), str),
    "FVS_CLIENT_SECRET_ENV": (("auth", "client_secret_env"), str),
    "FVS_CERTIFICATE_PATH": (("auth", "certificate_path"), str),
}
ENV_FALLBACKS = {"FVS_CLIENT_ID": "AZURE_CLIENT_ID", "FVS_TENANT_ID": "AZURE_TENANT_ID",
                 "FVS_CERTIFICATE_PATH": "AZURE_CLIENT_CERTIFICATE_PATH"}
# variables read elsewhere (not option paths)
ENV_OTHER = ("FVS_ENV", "FVS_ENV_FILE", "FVS_ALIASES_FILE")
# per-alias variables: FVS_<ALIAS>_<SETTING>; SETTING -> alias setting or option path
ALIAS_ENV_SETTINGS: Dict[str, Any] = {
    "TABLE": "table", "KEY": "key", "TEXT": "text", "TITLE": "title", "FILTERS": "filters",
    "COLUMNS": "columns", "SEARCHABLE": "searchable", "EVENTHOUSE": "eventhouse", "DATABASE": "database",
    "INDEX_NAME": ("target", "index_name"), "INDEX_SUFFIX": ("target", "index_suffix"),
    "DELETE_COLUMN": ("source", "delete_column"),
    "WHERE": ("source", "where"), "OPTIONS": "options",
}
_LIST_SETTINGS = ("filters", "columns", "searchable")


# Names an env file may set besides FVS_*: only when passed in allow= by code, and never one of the
# forbidden names below (proxies, TLS trust, interpreter and loader settings, Azure secrets and
# identity endpoints), which would let whoever can edit the file read or redirect traffic.
ENV_FILE_EXTRA_ALLOWED = ("AZURE_CLIENT_ID", "AZURE_TENANT_ID")
_ENV_FILE_FORBIDDEN = re.compile(
    r"^(.*_PROXY|ALL_PROXY|NO_PROXY|SSL_CERT_.*|REQUESTS_CA_BUNDLE|CURL_CA_BUNDLE|.*CA_BUNDLE|PYTHON.*|LD_.*|DYLD_.*|"
    r"PATH|HOME|AZURE_CLIENT_SECRET|AZURE_CLIENT_CERTIFICATE.*|AZURE_PASSWORD|AZURE_USERNAME|AZURE_AUTHORITY_HOST|"
    r"AZURE_FEDERATED_TOKEN_FILE|IDENTITY_.*|MSI_.*|AZURE_POD_IDENTITY.*|FVS_ENV_FILE)$", re.IGNORECASE)


def load_env_file(path: str, *, override: bool = False, allow: Sequence[str] = ()) -> Dict[str, str]:
    """Load KEY=VALUE lines (a .env file) into os.environ. Blank lines and # comments are skipped;
    values may be quoted; 'export ' prefixes are allowed. Existing variables win unless override=True.
    Returns the variables that were set.

    Only FVS_* names are accepted, plus names in allow= that are also in ENV_FILE_EXTRA_ALLOWED
    (AZURE_CLIENT_ID, AZURE_TENANT_ID). Any other name is an error, so a file kept in a shared
    location (for example Lakehouse Files/) cannot set HTTPS_PROXY, SSL_CERT_FILE, Azure secrets or
    other variables that change where traffic goes or which identity is used. FVS_ENV_FILE is not
    accepted in a file (no chained files). An unquoted value with " #" is an error: quote it."""
    extra = {a.upper() for a in allow}
    bad = extra - set(ENV_FILE_EXTRA_ALLOWED)
    if bad:
        raise ValueError(f"load_env_file(allow=...) may only name {list(ENV_FILE_EXTRA_ALLOWED)}, not {sorted(bad)}")
    done: Dict[str, str] = {}
    pairs: List[Any] = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            if "=" not in line:
                raise ValueError(f"{path}:{n}: expected KEY=VALUE")
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            elif " #" in v or "\t#" in v:
                raise ValueError(f"{path}:{n}: {k}: quote values that contain ' #' (comments go on their own line)")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                raise ValueError(f"{path}:{n}: invalid variable name {k!r}")
            if _ENV_FILE_FORBIDDEN.match(k) or not (k.startswith("FVS_") or k.upper() in extra):
                raise ValueError(f"{path}:{n}: {k} may not be set from an env file (only FVS_* names"
                                 + (f" and {sorted(extra)}" if extra else "") + ")")
            pairs.append((k, v))
    for k, v in pairs:                    # nothing is set unless every line is valid
        if override or k not in os.environ:
            os.environ[k] = v
            done[k] = v
    return done


_ENV_FILE_LOADED: Dict[str, bool] = {}


def _auto_env_file() -> None:
    p = os.environ.get(ENV_FILE_ENV)
    if p and not _ENV_FILE_LOADED.get(p):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{ENV_FILE_ENV}={p} but that file does not exist")
        load_env_file(p)
        _ENV_FILE_LOADED[p] = True


def _getenv(name: str) -> Optional[str]:
    v = os.environ.get(name)
    if (v is None or v == "") and name in ENV_FALLBACKS:
        v = os.environ.get(ENV_FALLBACKS[name])
    return v if v not in (None, "") else None


def _set_path(d: Dict[str, Any], path, value) -> None:
    cur = d
    for k in path[:-1]:
        cur = cur.setdefault(k, {})
    cur[path[-1]] = value


def env_options() -> Dict[str, Any]:
    """Options from the deployment variables (FVS_*) that are set."""
    _auto_env_file()
    out: Dict[str, Any] = {}
    for var, (path, typ) in ENV_OPTIONS.items():
        v = _getenv(var)
        if v is None:
            continue
        try:
            _set_path(out, path, typ(v))
        except ValueError as e:
            raise ValueError(f"environment variable {var}={v!r}: expected {typ.__name__}") from e
    return out


def env_prefix(alias: str) -> str:
    """FVS_<ALIAS>_: SupportArticles -> FVS_SUPPORT_ARTICLES_, product-faq -> FVS_PRODUCT_FAQ_."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(alias))
    return "FVS_" + re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").upper() + "_"


def alias_env(alias: str, prefix: Optional[str] = None) -> Dict[str, Any]:
    """The alias settings given by FVS_<ALIAS>_* variables (lists are comma-separated; OPTIONS is JSON)."""
    _auto_env_file()
    pre = prefix or env_prefix(alias)
    out: Dict[str, Any] = {}
    for suffix, target in ALIAS_ENV_SETTINGS.items():
        v = _getenv(pre + suffix)
        if v is None:
            continue
        if target == "options":
            out["options"] = _merge_loose(out.get("options", {}), _load(v))
        elif isinstance(target, tuple):
            out.setdefault("options", {})
            _set_path(out["options"], target, v)
        elif target in _LIST_SETTINGS:
            out[target] = [c.strip() for c in v.split(",") if c.strip()]
        else:
            out[target] = v
    return out


def check_environment(aliases: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Which FVS_* variables are set, what each one sets, and which look misspelt (not recognised)."""
    _auto_env_file()
    prefixes = [env_prefix(a) for a in (aliases or [])]
    known, unknown = {}, []
    for var in sorted(k for k in os.environ if k.startswith("FVS_")):
        if var in ENV_OPTIONS:
            known[var] = ".".join(ENV_OPTIONS[var][0])
        elif var in ENV_OTHER:
            known[var] = var.lower()
        elif any(var.startswith(p) and var[len(p):] in ALIAS_ENV_SETTINGS for p in prefixes):
            known[var] = "alias " + next(p for p in prefixes if var.startswith(p))[4:-1].lower() + "." + \
                next(var[len(p):].lower() for p in prefixes if var.startswith(p))
        elif any(var.endswith("_" + s) for s in ALIAS_ENV_SETTINGS):
            s = next(s for s in sorted(ALIAS_ENV_SETTINGS, key=len, reverse=True) if var.endswith("_" + s))
            known[var] = f"per-alias setting {s.lower()} for prefix {var[:-len(s)]} (alias not checked)"
        else:
            hint = difflib.get_close_matches(var, list(ENV_OPTIONS) + list(ENV_OTHER), n=1)
            unknown.append(var + (f" (did you mean {hint[0]}?)" if hint else ""))
    return {"environment": os.environ.get(ENV_NAME_ENV), "set": known, "unrecognised": unknown}


# ============================================================================ aliases
# An alias file maps short names to the settings of an index, so code only says
#     SearchClient.from_alias("SupportArticles")
# File: JSON object  {"_defaults": {...}, "SupportArticles": {"table": ..., "key": ..., "text": ..., ...}}
# Values may use ${ENV_VAR} or ${ENV_VAR:-default}, so one file serves dev, test and prod.
ALIAS_KEYS = ("table", "key", "text", "title", "filters", "columns", "searchable", "eventhouse", "database",
              "options", "description", "env_prefix")
ALIAS_FILE_ENV = "FVS_ALIASES_FILE"
ALIAS_FILE_NAMES = ("fvs_aliases.jsonc", "fvs_aliases.json", "search_tables.jsonc", "search_tables.json")
ALIAS_DEFAULT_DIRS = (".", "/lakehouse/default/Files", "/lakehouse/default/Files/search")
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(v, where: str):
    if isinstance(v, str):
        def one(m):
            val = os.environ.get(m.group(1))
            if val is None:
                if m.group(2) is None:
                    raise ValueError(f"{where}: environment variable {m.group(1)} is not set "
                                     f"(set it, or write ${{{m.group(1)}:-default}})")
                return m.group(2)
            return val
        return _VAR.sub(one, v)
    if isinstance(v, list):
        return [_expand(x, where) for x in v]
    if isinstance(v, dict):
        return {k: _expand(x, f"{where}.{k}") for k, x in v.items()}
    return v


def find_alias_file(path: Optional[str] = None) -> str:
    """The alias file: path=, else env FVS_ALIASES_FILE, else fvs_aliases.json / search_tables.json in the
    working directory or the default Lakehouse Files (/lakehouse/default/Files[/search])."""
    if path:
        if not os.path.exists(path):
            raise FileNotFoundError(f"alias file {path} not found")
        return path
    env = os.environ.get(ALIAS_FILE_ENV)
    if env:
        if not os.path.exists(env):
            raise FileNotFoundError(f"{ALIAS_FILE_ENV}={env} but that file does not exist")
        return env
    tried = []
    envname = os.environ.get(ENV_NAME_ENV)
    groups = ([tuple(f"fvs_aliases.{envname}{ext}" for ext in (".jsonc", ".json"))] if envname else []) \
        + [ALIAS_FILE_NAMES]
    for names in groups:          # an environment-specific file wins over the generic ones
        found = []
        for d in ALIAS_DEFAULT_DIRS:
            for n in names:
                p = os.path.join(d, n)
                tried.append(p)
                if os.path.exists(p) and os.path.realpath(p) not in {os.path.realpath(x) for x in found}:
                    found.append(p)
        if len(found) > 1:
            raise ValueError("more than one alias file found: " + ", ".join(found) + ". Keep one, or choose with "
                             "aliases_file= or env FVS_ALIASES_FILE")
        if found:
            _log.info("fabric_search: using alias file %s", found[0])
            return found[0]
    raise FileNotFoundError("no alias file: pass aliases_file=, set env FVS_ALIASES_FILE, or create one of "
                            + ", ".join(tried))


def load_aliases(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Every alias in the file, with _defaults merged in (not yet ${VAR}-expanded)."""
    p = find_alias_file(path)
    with open(p, encoding="utf-8") as fh:
        try:
            data = json.loads(strip_json_comments(fh.read()))
        except json.JSONDecodeError as e:
            raise ValueError(f"alias file {p} is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"alias file {p} must be a JSON object of alias -> settings")
    defaults = data.get("_defaults", {}) or {}
    out = {}
    for name, entry in data.items():
        if name.startswith("_"):
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"alias {name!r} in {p} must be an object")
        for k in list(defaults) + list(entry):
            if k not in ALIAS_KEYS:
                hint = difflib.get_close_matches(k, ALIAS_KEYS, n=1)
                raise ValueError(f"alias {name!r}: unknown setting {k!r}" +
                                 (f"; did you mean {hint[0]!r}?" if hint else f"; valid: {list(ALIAS_KEYS)}"))
        merged = {**copy.deepcopy(defaults), **copy.deepcopy(entry)}
        if isinstance(defaults.get("options"), (dict, str)) and "options" in entry:
            merged["options"] = _merge_loose(_load(defaults["options"]), _load(entry["options"]))
        out[name] = merged
    seen: Dict[str, str] = {}
    for name, e in out.items():
        pre = (e.get("env_prefix") or env_prefix(name)).upper()
        if pre in seen:
            raise ValueError(f"aliases {seen[pre]!r} and {name!r} in {p} share the variable prefix {pre}; "
                             "rename one or give it an \"env_prefix\"")
        seen[pre] = name
    return out


def _merge_loose(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge_loose(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else copy.deepcopy(v)
    return out


def resolve_alias(alias: str, path: Optional[str] = None) -> Dict[str, Any]:
    """One alias's settings with _defaults merged and ${VAR} expanded. Alias names match case-insensitively."""
    al = load_aliases(path)
    hit = alias if alias in al else next((k for k in al if k.lower() == str(alias).lower()), None)
    if hit is None:
        sug = difflib.get_close_matches(str(alias), list(al), n=1)
        raise LookupError(f"no alias {alias!r} in {find_alias_file(path)}" +
                          (f"; did you mean {sug[0]!r}?" if sug else f"; available: {sorted(al) or 'none'}"))
    e = _expand(al[hit], hit)
    over = alias_env(hit, e.get("env_prefix"))              # FVS_<ALIAS>_* beat the file
    from_env = set(over)
    if "options" in over:
        from_env |= {"options." + ".".join(path) for path in _paths(over["options"])}
        e["options"] = _merge_loose(_load(e.get("options")), over.pop("options"))
    e.update(over)
    e["options"] = _load(e.get("options"))
    e["_alias"], e["_from_env"] = hit, from_env
    _apply_location_env(e)
    if not e.get("table"):
        raise ValueError(f"alias {hit!r} needs a 'table'")
    return e


def _paths(d: Dict[str, Any], pre=()):
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _paths(v, pre + (k,))
        else:
            yield pre + (k,)


# Deployment variables that say WHERE things live. They beat the alias file (a file that hard-codes a
# dev Eventhouse must not quietly win in prod); per-alias variables and code arguments still beat them.
LOCATION_ENV = {"FVS_EVENTHOUSE": ("target", "eventhouse"), "FVS_DATABASE": ("target", "database"),
                "FVS_WORKSPACE": ("source", "workspace"), "FVS_LAKEHOUSE": ("source", "lakehouse")}


def _apply_location_env(e: Dict[str, Any]) -> None:
    """Deployment variables beat values from the alias file, with a warning when they differ. The per-alias
    variables (FVS_<ALIAS>_*) still win."""
    from_env, options = e["_from_env"], e["options"]
    for var, (sec, key) in LOCATION_ENV.items():
        value = _getenv(var)
        if value is None:
            continue
        for holder, name, where in ((e if sec == "target" else {}, key, key),
                                    (options.get(sec) or {}, key, f"options.{sec}.{key}")):
            if holder.get(name) not in (None, value) and where not in from_env:
                warnings.warn(f"alias {e['_alias']!r}: {where} {holder[name]!r} from the alias file is overridden by "
                              f"{var}={value!r}", UserWarning, stacklevel=4)
                holder[name] = value


# ============================================================================ naming
_SAFE = re.compile(r"[^A-Za-z0-9_]")


def safe_name(col: str) -> str:
    """A column name usable as a field / KQL column name: letters, digits, underscore, not starting
    with a digit, and not one of the hidden fvs_ prefixes."""
    s = _SAFE.sub("_", str(col).strip()).strip("_") or "col"
    if s[0].isdigit():
        s = "c_" + s
    if s.lower().startswith("fvs_"):
        s = "src_" + s
    return s


def index_base(table: str, index_name: Optional[str] = None, index_suffix: Optional[str] = None) -> str:
    """The index name for a table: index_name, else "<table>_search", else "<table>_<suffix>_search"."""
    if index_name:
        return index_name
    suf = f"_{safe_name(index_suffix).lower()}" if index_suffix else ""
    return f"{safe_name(table).lower()}{suf}_search"


# ============================================================================ helpers
_SPARK_EDM = {"string": "Edm.String", "int": "Edm.Int32", "integer": "Edm.Int32", "short": "Edm.Int32",
              "byte": "Edm.Int32", "smallint": "Edm.Int32", "tinyint": "Edm.Int32", "bigint": "Edm.Int64",
              "long": "Edm.Int64", "double": "Edm.Double", "float": "Edm.Double", "boolean": "Edm.Boolean",
              "timestamp": "Edm.DateTimeOffset", "timestamp_ntz": "Edm.DateTimeOffset", "date": "Edm.DateTimeOffset",
              "array<string>": "Collection(Edm.String)"}
_KQL_EDM = {"string": "Edm.String", "int": "Edm.Int32", "long": "Edm.Int64", "real": "Edm.Double",
            "double": "Edm.Double", "decimal": "Edm.Double", "bool": "Edm.Boolean", "boolean": "Edm.Boolean",
            "datetime": "Edm.DateTimeOffset"}


def _notebook_context() -> Dict[str, Any]:
    try:
        import notebookutils  # type: ignore
        return dict(notebookutils.runtime.context)
    except Exception:  # noqa: BLE001 - not in a Fabric notebook
        return {}


def _as_list(x) -> List[str]:
    return [] if x is None else [x] if isinstance(x, str) else [str(c) for c in x]


# ============================================================================ connection and aliases
def _location(alias: Optional[Dict[str, Any]] = None):
    """(Eventhouse, database, auth options)"""
    o = resolve_options(_merge_loose(env_options(), alias["options"] if alias else {}))
    alias = alias or {}
    endpoint = alias.get("eventhouse") or o["target"]["eventhouse"]
    database = alias.get("database") or o["target"]["database"]
    if not endpoint or not database:
        raise ValueError("where is the index? set FVS_EVENTHOUSE and FVS_DATABASE"
                         + (", or eventhouse and database of the alias" if alias else ""))
    return endpoint, database, o


def connection_settings(alias: Optional[str] = None, aliases_file: Optional[str] = None, credential=None) -> dict:
    endpoint, database, o = _location(resolve_alias(alias, aliases_file) if alias is not None else None)
    from ._destinations import kusto_audience
    from .identity import KUSTO_SCOPE
    kusto_audience(endpoint, None, KUSTO_SCOPE)         # check the host before a credential exists
    return {"endpoint": endpoint, "database": database,
            "credential": credential if credential is not None else _credential_for(o["auth"])}


def search_client_from_alias(cls, alias: str, *, aliases_file=None, credential=None, **kwargs):
    e = resolve_alias(alias, aliases_file)
    target = _location(e)[2]["target"]
    settings = connection_settings(alias, aliases_file, credential)
    name = index_base(e["table"], target["index_name"], target["index_suffix"])
    return cls(settings.pop("endpoint"), name, **{**settings, **kwargs})


def alias_index_arguments(alias: str, aliases_file: Optional[str] = None) -> Dict[str, Any]:
    e = resolve_alias(alias, aliases_file)
    if not e.get("key") or not e.get("text"):
        raise ValueError(f"alias {e['_alias']!r} needs a 'key' and a 'text' column to create its index")
    return {k: e.get(k) for k in ("table", "key", "text", "title", "options")} | \
           {k: _as_list(e.get(k)) for k in ("filters", "columns", "searchable")}


# ============================================================================ index over a table
def _column_types(conn, table: str, columns: Sequence[str], o: Dict[str, Any]) -> Dict[str, str]:
    """Edm type per column: options "types", else the schema of the table, else Edm.String."""
    found: Dict[str, str] = {}
    try:
        if o["source"]["type"] == "eventhouse":
            from ._engines.kql import q
            rows = conn.query(f"{q(table)} | getschema | project ColumnName, ColumnType")[0]
            found = {r["ColumnName"]: _KQL_EDM.get(str(r["ColumnType"]).lower(), "Edm.String") for r in rows}
        else:
            from ._ingest.reader import active_spark
            spark = active_spark()
            if spark is not None:
                found = {f.name: _SPARK_EDM.get(f.dataType.simpleString(), "Edm.String")
                         for f in spark.table(table).schema.fields}
    except Exception as e:  # noqa: BLE001 - "types" can still say what the columns are
        warnings.warn(f"could not read the schema of {table}: {e}")
    missing = [c for c in columns if found and c not in found]
    if missing:
        raise ValueError(f"columns not in {table}: {missing}")
    unknown = [c for c in columns if not found and c not in o["types"]]
    if unknown:
        warnings.warn(f"the types of {unknown} are not known and default to strings; set options types")
    return {c: o["types"].get(c) or found.get(c) or "Edm.String" for c in columns}


def _lakehouse(source: Dict[str, Any]):
    ctx = _notebook_context()
    ws, lh = source["workspace"] or ctx.get("currentWorkspaceId"), source["lakehouse"] or ctx.get("defaultLakehouseId")
    if not ws or not lh:
        raise ValueError("which Lakehouse? set options source.workspace and source.lakehouse, or run in a Fabric "
                         "notebook with a default lakehouse")
    return ws, lh


def _reranker(o: Dict[str, Any]):
    from ._query.ai import SemanticReranker, check_webapi_target
    from .identity import check_cognitive_endpoint
    from .indexes.models import RerankerOptions
    r = o["reranker"]
    kw: Dict[str, Any] = {"kind": r["kind"], "window": int(r["window"]), "cache_size": r["cache_size"]}
    if r["kind"] == "onnxCrossEncoder":
        kw.update(model_path=r["model_path"], tokenizer_path=r["tokenizer_path"])
    elif r["kind"] == "webApi":
        if not r["url"]:
            raise ValueError("reranker.kind=webApi needs reranker.url")
        check_webapi_target(r["url"], None)
        kw.update(url=r["url"])
    elif r["kind"] == "azureOpenAIChat":
        endpoint = r["endpoint"] or o["embedding"]["endpoint"]
        if not r["deployment"]:
            raise ValueError("reranker.kind=azureOpenAIChat needs reranker.deployment")
        check_cognitive_endpoint(endpoint)
        kw.update(endpoint=endpoint, deployment=r["deployment"])
    params = RerankerOptions(**kw)
    SemanticReranker.check_parameters(params)
    return params


def index_from_table(conn, table: str, *, key: str, text: str, title: Optional[str] = None,
                     filters: Sequence[str] = (), columns: Sequence[str] = (), searchable: Sequence[str] = (),
                     index_name: Optional[str] = None, options=None):
    """The SearchIndex, with its data source and search defaults, for an existing table."""
    from .identity import check_cognitive_endpoint
    from .indexes import models as M
    if not table or not key or not text:
        raise ValueError("table, key and text are required")
    o = resolve_options(_merge_loose(env_options(), _load(options)))
    filters, columns, searchable = _as_list(filters), _as_list(columns), _as_list(searchable)
    cols = [key, text, *([title] if title else []), *filters, *columns, *searchable]
    dup = sorted({c for c in cols if cols.count(c) > 1})
    if dup:
        raise ValueError(f"each column may appear once across key, text, title, filters, columns and searchable: {dup}")
    name = index_base(table, index_name or o["target"]["index_name"], o["target"]["index_suffix"])
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]{1,126}", name):
        raise ValueError(f"index name {name!r}: use lowercase letters, digits and underscores (2-127 characters)")
    field = {c: safe_name(c) for c in cols}
    if len(set(field.values())) != len(field):
        raise ValueError("two columns map to the same field name after cleaning; rename one with a view")
    chunked, vector = bool(o["chunking"]["enabled"]), f"{field[text]}_vector"
    clash = ({vector} | ({"chunk_id"} if chunked else set())) & set(field.values())
    if clash:
        raise ValueError(f"column names clash with generated fields {sorted(clash)}; rename the column with a view")

    # Endpoints and the predicate can come from files and variables: check them before anything is sent.
    e = o["embedding"]
    if not e["endpoint"]:
        raise ValueError("which embedding model? set options embedding.endpoint (https://<resource>.openai.azure.com) "
                         "or FVS_AOAI_ENDPOINT")
    check_cognitive_endpoint(e["endpoint"])
    check_where(o["source"]["where"])
    reranker = _reranker(o) if o["search"]["semantic"] else None

    types = _column_types(conn, table, cols, o)
    key_field = "chunk_id" if chunked else field[key]
    fields = [M.SimpleField(name=key_field, type="Edm.String", key=True, filterable=True)]
    if chunked:
        fields.append(M.SimpleField(name=field[key], type="Edm.String", filterable=True))
    fields += [M.SearchableField(name=field[c]) for c in [*([title] if title else []), text, *searchable]]
    fields += [M.SimpleField(name=field[c], type=types[c], filterable=True, facetable=True,
                             sortable=not types[c].startswith("Collection")) for c in filters]
    fields += [M.SimpleField(name=field[c], type=types[c]) for c in columns]
    model = dict(endpoint=e["endpoint"], deployment=e["deployment"], model=e["model"] or e["deployment"],
                 dimensions=int(e["dimensions"]))
    fields.append(M.VectorField(name=vector, dimensions=model["dimensions"]))

    skills: List[Any] = []
    if chunked:
        c = o["chunking"]
        skills.append(M.SplitSkill(source=field[text], max_length=int(c["max_chars"]), overlap=int(c["overlap"])))
    skills.append(M.AzureOpenAIEmbeddingSkill(source=field[text], target=vector, **model))
    s = o["source"]
    common = dict(table=table, skills=skills, parent_key_field=field[key] if chunked else None,
                  delete_column=s["delete_column"], delete_marker=s["delete_marker"],
                  reuse_embeddings=e["reuse_unchanged"],
                  field_mappings=[M.FieldMapping(source=c, target=f) for c, f in {**field, key: key_field}.items()
                                  if c != f])
    if s["type"] == "eventhouse":
        source = M.DataSource(kind="eventhouseTable", where=s["where"], **common)
    else:
        if s["where"]:
            raise ValueError("source.where is for Eventhouse tables; use a view of the Lakehouse table")
        ws, lh = _lakehouse(s)
        source = M.DataSource(kind="lakehouseTable", workspace=ws, lakehouse=lh, **common)
    v, search = o["vector"], o["search"]
    return M.SearchIndex(
        name=name, fields=fields, description=f"Search over {table}",
        vector_profiles=[M.VectorSearchProfile(metric=v["metric"], build_effort=v["build_effort"],
                                               search_effort=v["search_effort"],
                                               vectorizer=M.AzureOpenAIVectorizer(**model))],
        semantic_configurations=[M.SemanticConfiguration(title_field=field[title] if title else None,
                                                         content_fields=[field[text]], reranker=reranker)]
        if search["semantic"] else [],
        default_semantic_configuration="default" if search["semantic"] else None, data_source=source,
        search_defaults=M.SearchDefaults(mode=search["mode"], semantic=search["semantic"], top=int(search["top"]),
                                         k=int(v["k"]), select=search["select"],
                                         group_by=field[key] if chunked and search["group_chunks"] else None))
