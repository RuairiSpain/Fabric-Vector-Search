"""fabric_vecsearch.preview.simple: semantic search over an existing table, in a few lines.

    from fabric_vecsearch.preview.simple import SearchTable

    st = SearchTable("support_articles", key="article_id", text="body", title="headline",
                     filters=["category", "published_at"],
                     eventhouse="https://<id>.<region>.kusto.fabric.microsoft.com", database="VectorsDB",
                     options='{"embedding": {"endpoint": "https://<aoai>.openai.azure.com"}}')
    st.build()                                   # index + embeddings + e-means vector index
    for hit in st.search("how do I reset my password", filter="category eq 'account'"):
        print(hit["score"], hit["headline"])
    st.refresh()                                 # schedule this: new/changed rows, then index upkeep

Later, anywhere (another notebook, a job, an API) - only the name is needed:

    st = SearchTable.open("support_articles")    # table, columns and options come from the saved definition
    st.search("refund policy")
    st.refresh()                                 # incremental: new / changed / deleted rows
    st.reindex()                                 # retrain the e-means clusters only (no re-embedding)

You pick the source table and its columns. Everything else is named and configured for you:
  * index, data source, skillset and indexer names derived from the table name;
  * field names = your column names (made safe), vector field = "<text>_vector";
  * cosine similarity with L2-normalised vectors, balanced build/search effort;
  * chunking of long text (2,000 characters, 200 overlap), hybrid (keyword + vector) search,
    in-process semantic reranking, automatic re-index thresholds.
Override any of it with a JSON string (or dict, or path to a .json file) in options=.
DEFAULT_OPTIONS lists every option; unknown keys are rejected with a suggestion.

Under the hood this drives the AI Search-compatible client SDK (fabric_vecsearch.preview.documents)
and the root e-means package (fabric_vecindex). st.index_client, st.indexer_client and st.client expose
those objects for anything advanced.
"""
from __future__ import annotations

import copy
import difflib
import json
import logging
import os
import re
import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from .documents._capabilities import _Profiled, check_pipeline_target, preview_enabled, require_preview, require_search_preview
from .documents._errors import PreviewFeatureNotAvailable
from .documents.indexes._index_client import _reject_table_drop

_log = logging.getLogger(__name__)

__all__ = ["SearchTable", "DEFAULT_OPTIONS", "resolve_options", "derive_names", "LOCKED_OPTIONS",
           "load_aliases", "resolve_alias", "find_alias_file", "strip_json_comments", "env_options", "alias_env",
           "env_prefix", "load_env_file", "check_environment", "ENV_OPTIONS", "ALIAS_ENV_SETTINGS", "index_base",
           "check_where", "LOCATION_ENV"]

# Every option, with its default. Keep the docs table (docs/17) in sync: a test checks it.
DEFAULT_OPTIONS: Dict[str, Any] = {
    "source": {
        "type": "lakehouse",           # "lakehouse" (Delta table) | "eventhouse" (KQL table)
        "workspace": None,             # Lakehouse: workspace id or name; default = the notebook's workspace
        "lakehouse": None,             # Lakehouse: lakehouse id or name; default = the notebook's default lakehouse
        "change_column": None,         # monotonic column (modified time / version): refresh() reads only newer rows
        "delete_column": None,         # soft-delete flag column: rows with delete_marker are removed from the index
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
        "collapse": True,              # chunked tables: one hit per source row (its best chunk)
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
    "index": {
        "train": "auto",               # auto (when Spark is available) | always | never
        "policy": "auto",              # auto | recommend | off  (automatic re-index)
        "mse_ratio_max": 1.20,
        "new_rows_fraction_max": 0.50,
        "recall_min": 0.90,
        "imbalance_max": 3.0,
        "max_index_age_days": 30,
        "min_hours_between_reindex": 12,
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
    ("index", "train"): ("auto", "always", "never"),
    ("index", "policy"): ("auto", "recommend", "off"),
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



# Options fixed when the index is built: changing them needs a full rebuild with the complete constructor.
# Every other option (search, reranker, index thresholds, effort, auth, source change tracking) can be
# overridden when opening an existing search table.
LOCKED_OPTIONS = ("embedding", "chunking", "types", "target", "vector.metric", "source.type",
                  "source.workspace", "source.lakehouse")
SPEC_KIND = "searchTable"          # registry kind holding SearchTable definitions
CLAIM_KIND = "searchTableBuild"    # registry kind holding build claims (one build per index at a time)
BUILD_CLAIM_MINUTES = 240
SPEC_FORMAT = 1


def _locked_changes(saved: Dict[str, Any], override: Dict[str, Any]) -> List[str]:
    out = []
    for sec, val in override.items():
        if sec not in saved:
            continue
        for key, v in (val.items() if isinstance(val, dict) else [(None, val)]):
            path = sec if key is None else f"{sec}.{key}"
            if sec in LOCKED_OPTIONS or path in LOCKED_OPTIONS:
                cur = saved[sec] if key is None else saved[sec].get(key)
                if v != cur:
                    out.append(path)
    return out


def _credential_for(auth: Dict[str, Any]):
    from .documents import credentials as C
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
# Deployment settings come from environment variables, so the same notebooks, alias file and code run in
# dev, test and prod. Precedence, lowest to highest:
#   DEFAULT_OPTIONS < deployment variables (FVS_*) < alias file _defaults < the alias
#   < per-alias variables (FVS_<ALIAS>_*) < arguments passed in code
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
    "FVS_INDEX_TRAIN": (("index", "train"), str),
    "FVS_REINDEX_POLICY": (("index", "policy"), str),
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
    "CHANGE_COLUMN": ("source", "change_column"), "DELETE_COLUMN": ("source", "delete_column"),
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
# An alias file maps short names to everything a SearchTable needs, so code only says
#     SearchTable(alias="SupportArticles")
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
            _log.info("fabric_vecsearch: using alias file %s", found[0])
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
    e["_alias"] = hit
    e["_from_env"] = from_env
    e["_file"] = find_alias_file(path)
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


def _apply_location_env(e: Dict[str, Any], given: Dict[str, Any], vals: Dict[str, Any], opts: Dict[str, Any],
                        code_opts: Dict[str, Any]) -> None:
    """FVS_EVENTHOUSE / FVS_DATABASE / FVS_WORKSPACE / FVS_LAKEHOUSE beat values from the alias file,
    with a warning when they differ. Per-alias variables (FVS_<ALIAS>_*) and code arguments still win."""
    from_env = e.get("_from_env", set())
    for var, (sec, key) in LOCATION_ENV.items():
        envv = _getenv(var)
        if envv is None:
            continue
        if sec == "target" and given.get(key) is None and key not in from_env and vals.get(key) not in (None, envv):
            warnings.warn(f"alias {e['_alias']!r}: {key} {vals[key]!r} from the alias file is overridden by "
                          f"{var}={envv!r}", UserWarning, stacklevel=3)
            vals[key] = envv
        cur = (opts.get(sec) or {}).get(key)
        if cur not in (None, envv) and f"options.{sec}.{key}" not in from_env and \
                (code_opts.get(sec) or {}).get(key) is None:
            warnings.warn(f"alias {e['_alias']!r}: options {sec}.{key} {cur!r} from the alias file is overridden by "
                          f"{var}={envv!r}", UserWarning, stacklevel=3)
            opts.setdefault(sec, {})[key] = envv


# source.where checks live in documents/_where.py (shared with the indexer's container.query)
from .documents._where import check_where  # noqa: E402,F401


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


def derive_names(table: str, key: str, text: str, *, chunking: bool, index_name: Optional[str] = None,
                 index_suffix: Optional[str] = None) -> Dict[str, str]:
    """Every generated name for a source table. Deterministic: the same table and columns always give
    the same names, so build() and refresh() in different sessions find the same objects."""
    base = index_base(table, index_name, index_suffix)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]{1,126}", base):
        raise ValueError(f"index name {base!r}: use lowercase letters, digits and underscores (2-127 characters)")
    t = safe_name(text)
    return {
        "index": base,
        "data_source": f"{base}_source",
        "skillset": f"{base}_skills",
        "indexer": f"{base}_indexer",
        "key_field": "chunk_id" if chunking else safe_name(key),
        "parent_field": safe_name(key) if chunking else "",
        "text_field": t,
        "vector_field": f"{t}_vector",
        "vector_profile": f"{base}_profile",
        "algorithm": f"{base}_emeans",
        "vectorizer": f"{base}_vectorizer",
        "semantic_config": f"{base}_semantic",
        "embedding_cache": f"{base}_embcache",
    }


# ============================================================================ helpers
_SPARK_EDM = {"string": "Edm.String", "int": "Edm.Int32", "integer": "Edm.Int32", "short": "Edm.Int32",
              "byte": "Edm.Int32", "smallint": "Edm.Int32", "tinyint": "Edm.Int32", "bigint": "Edm.Int64",
              "long": "Edm.Int64", "double": "Edm.Double", "float": "Edm.Double", "boolean": "Edm.Boolean",
              "timestamp": "Edm.DateTimeOffset", "timestamp_ntz": "Edm.DateTimeOffset", "date": "Edm.DateTimeOffset",
              "array<string>": "Collection(Edm.String)"}
_KQL_EDM = {"string": "Edm.String", "int": "Edm.Int32", "long": "Edm.Int64", "real": "Edm.Double",
            "double": "Edm.Double", "decimal": "Edm.Double", "bool": "Edm.Boolean", "boolean": "Edm.Boolean",
            "datetime": "Edm.DateTimeOffset"}


def _spark():
    try:
        from pyspark.sql import SparkSession  # type: ignore
        return SparkSession.getActiveSession()
    except Exception:  # noqa: BLE001 - not in a Spark runtime
        return None


def _notebook_context() -> Dict[str, Any]:
    try:
        import notebookutils  # type: ignore
        return dict(notebookutils.runtime.context)
    except Exception:  # noqa: BLE001 - not in a Fabric notebook
        return {}


def _as_list(x) -> List[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return [str(c) for c in x]


def _kusto_scope(endpoint, hooks):
    from .documents._destinations import kusto_audience
    from .documents.credentials import KUSTO_SCOPE
    return kusto_audience(endpoint, hooks.get("fabric_kusto_audience"), KUSTO_SCOPE)


# ============================================================================ the facade
class SearchTable(_Profiled):
    """Semantic (hybrid vector + keyword) search over one existing Lakehouse or Eventhouse table.

    table     source table name (never modified)
    key       its unique id column
    text      the text column to embed and search
    title     optional title column (searched and shown, also used by the reranker)
    filters   columns to filter, facet and sort on (types read from the table)
    columns   other columns to return with results (not searched)
    searchable extra text columns for keyword search (not embedded)
    eventhouse, database  where the search index lives (or options target.*, or env FVS_EVENTHOUSE / FVS_DATABASE)
    options   JSON string / dict / .json path overriding DEFAULT_OPTIONS
    credential  any Azure credential; default chosen by options auth.mode
    """

    def __init__(self, table: Optional[str] = None, *, key: Optional[str] = None, text: Optional[str] = None,
                 title: Optional[str] = None, filters: Optional[Sequence[str]] = None,
                 columns: Optional[Sequence[str]] = None, searchable: Optional[Sequence[str]] = None,
                 eventhouse: Optional[str] = None, database: Optional[str] = None,
                 options: Union[str, dict, None] = None, credential=None, alias: Optional[str] = None,
                 aliases_file: Optional[str] = None, **fabric_hooks):
        self._capture_profile()
        self.alias = None
        if alias is not None:
            e = resolve_alias(alias, aliases_file)
            given = dict(table=table, key=key, text=text, title=title, filters=filters, columns=columns,
                         searchable=searchable, eventhouse=eventhouse, database=database)
            vals = {k: (v if v is not None else e.get(k)) for k, v in given.items()}   # explicit args win
            code_opts = _load(options)
            opts = _merge_loose(_load(e.get("options")), code_opts)
            _apply_location_env(e, given, vals, opts, code_opts)
            if not vals["table"]:
                raise ValueError(f"alias {e['_alias']!r} needs a 'table'")
            if not vals["key"] or not vals["text"]:
                # short alias (table + location only): the rest comes from the definition build() saved
                ox = _merge_loose(env_options(), opts).get("target", {})
                name = index_base(vals["table"], ox.get("index_name"), ox.get("index_suffix"))
                st = self._open(self._preview_enabled, name, eventhouse=vals["eventhouse"], database=vals["database"],
                                options=opts or None, credential=credential, **fabric_hooks)
                self.__dict__.update(st.__dict__)
                self.alias = e["_alias"]
                return
            table, key, text, title = vals["table"], vals["key"], vals["text"], vals["title"]
            filters, columns, searchable = vals["filters"], vals["columns"], vals["searchable"]
            eventhouse, database, options = vals["eventhouse"], vals["database"], opts
            self.alias = e["_alias"]
        if not table or not key or not text:
            raise ValueError("table, key and text are required (or alias=\"<name>\" from an alias file)")
        self.table = str(table)
        self.opts = resolve_options(_merge_loose(env_options(), _load(options)))
        o = self.opts
        self.key, self.text, self.title = str(key), str(text), title
        self.filters, self.columns, self.searchable = _as_list(filters), _as_list(columns), _as_list(searchable)
        cols = [self.key, self.text] + ([title] if title else []) + self.filters + self.columns + self.searchable
        dup = {c for c in cols if cols.count(c) > 1}
        if dup:
            raise ValueError(f"each column may appear once across key/text/title/filters/columns/searchable: {sorted(dup)}")
        self.endpoint = eventhouse or o["target"]["eventhouse"] or os.environ.get("FVS_EVENTHOUSE")
        self.database = database or o["target"]["database"] or os.environ.get("FVS_DATABASE")
        if not self.endpoint or not self.database:
            raise ValueError("where should the index live? pass eventhouse= and database= (or options target.eventhouse"
                             " / target.database, or env FVS_EVENTHOUSE / FVS_DATABASE)")
        self.names = derive_names(self.table, self.key, self.text, chunking=bool(o["chunking"]["enabled"]),
                                  index_name=o["target"]["index_name"], index_suffix=o["target"]["index_suffix"])
        # source column -> index field
        self.field_of = {c: safe_name(c) for c in cols}
        if len(set(self.field_of.values())) != len(self.field_of):
            raise ValueError("two columns map to the same field name after cleaning; rename one with a view")
        generated = {self.names["vector_field"]} | ({"chunk_id"} if o["chunking"]["enabled"] else set())
        clash = generated & set(self.field_of.values())
        if clash:
            raise ValueError(f"column names clash with generated fields {sorted(clash)}; rename the column with a view")
        self._hooks = fabric_hooks
        self._cred = credential
        self._ic = self._ixc = self._client = None
        self._types: Optional[Dict[str, str]] = None
        self._check_config()

    def _check_config(self) -> None:
        """Endpoints and the source predicate can come from env files, alias files or variables, so they
        are checked before any token or text is sent: Eventhouse hosts must have exact operator approval, model
        endpoints Azure OpenAI / AI Services hosts, reranker URLs https. Extra hosts can be trusted
        in code only (credentials.trust_kusto_hosts / trust_cognitive_hosts)."""
        from .documents._ai import check_webapi_target
        from .documents.credentials import check_cognitive_endpoint
        if not self._hooks.get("fabric_connection"):
            _kusto_scope(self.endpoint, self._hooks)
        o = self.opts
        ep = o["embedding"]["endpoint"] or os.environ.get("FVS_AOAI_ENDPOINT")
        if ep:
            check_cognitive_endpoint(ep)
        if o["reranker"]["endpoint"]:
            check_cognitive_endpoint(o["reranker"]["endpoint"])
        if o["reranker"]["url"]:
            check_webapi_target(o["reranker"]["url"], None)
        check_where(o["source"]["where"])


    # ------------------------------------------------------------------ saved definition (open by name)
    @classmethod
    def open(cls, name: str, *, eventhouse: Optional[str] = None, database: Optional[str] = None,
             options: Union[str, dict, None] = None, credential=None, **fabric_hooks) -> "SearchTable":
        """Reconnect to a search table built earlier, by name only.

        name       the source table name used at build time ("support_articles") or the index name
                   ("support_articles_search")
        eventhouse, database  where the index lives; default env FVS_EVENTHOUSE / FVS_DATABASE
        options    optional JSON overrides for THIS session (search, reranker, index thresholds, effort,
                   auth, source change tracking). Options in LOCKED_OPTIONS (embedding, chunking, types,
                   target, vector.metric, source location) cannot change without a full rebuild.
                   Call save() to keep the overrides for everyone.
        credential any Azure credential; default chosen by options auth.mode (auto)
        """
        return cls._open(preview_enabled(), name, eventhouse=eventhouse, database=database, options=options,
                         credential=credential, **fabric_hooks)

    @classmethod
    def _open(cls, enabled, name, *, eventhouse, database, options, credential, **fabric_hooks):
        over = _load(options)
        envo = env_options()
        endpoint = eventhouse or envo.get("target", {}).get("eventhouse")
        db = database or envo.get("target", {}).get("database")
        if not endpoint or not db:
            raise ValueError("where is the index? pass eventhouse= and database= (or env FVS_EVENTHOUSE / FVS_DATABASE)")
        if not fabric_hooks.get("fabric_connection"):
            _kusto_scope(endpoint, fabric_hooks)
        if credential is None and not fabric_hooks.get("fabric_connection"):
            auth = _merge(DEFAULT_OPTIONS, {"auth": _merge_loose(envo.get("auth", {}), over.get("auth", {}))})["auth"]
            credential = _credential_for(auth)
        from .documents.indexes import SearchIndexClient
        ic = SearchIndexClient._from_profile(enabled, endpoint, credential, database=db,
                                             audience=fabric_hooks.get("fabric_kusto_audience"),
                                             fabric_connection=fabric_hooks.get("fabric_connection"))
        spec = None
        for candidate in dict.fromkeys([str(name), str(name).lower(), f"{safe_name(name).lower()}_search"]):
            rows = ic._reg.get(SPEC_KIND, candidate)
            if rows:
                spec = rows[0]["definition"]
                break
        if spec is None:
            known = [r["name"] for r in ic._reg.get(SPEC_KIND)]
            hint = difflib.get_close_matches(str(name).lower(), known, n=1)
            raise LookupError(f"no search table {name!r} in {db}" +
                              (f"; did you mean {hint[0]!r}?" if hint else f"; available: {sorted(known) or 'none'}") +
                              ". Build it first with SearchTable(table, key=..., text=...).build()")
        if int(spec.get("format", 1)) > SPEC_FORMAT:
            raise ValueError(f"search table {name!r} was saved by a newer fabric_vecsearch; upgrade the package")
        saved = spec["options"]
        locked = _locked_changes(saved, over)
        if locked:
            raise ValueError(f"options {locked} are fixed when the index is built. To change them, rebuild: "
                             f"SearchTable(<table>, key=..., text=..., options=...).build(rebuild=True)")
        merged = _merge(saved, {k: v for k, v in over.items()})
        # identity is per caller: auth comes from env / arguments, never from the saved definition
        merged["auth"] = _merge(DEFAULT_OPTIONS, {"auth": _merge_loose(envo.get("auth", {}), over.get("auth", {}))})["auth"]
        merged["target"]["eventhouse"], merged["target"]["database"] = endpoint, db
        st = cls._from_profile(enabled, spec["table"], key=spec["key"], text=spec["text"], title=spec.get("title"),
                               filters=spec.get("filters"), columns=spec.get("columns"),
                               searchable=spec.get("searchable"), eventhouse=endpoint, database=db,
                               options=merged, credential=credential, **fabric_hooks)
        st._ic = ic
        st._spec_saved = True
        return st

    check_environment = staticmethod(check_environment)

    @staticmethod
    def aliases(aliases_file: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """The aliases in the alias file: name -> table, key, text, eventhouse, database (unexpanded)."""
        return {n: {k: e.get(k) for k in ("table", "key", "text", "eventhouse", "database", "description")}
                for n, e in load_aliases(aliases_file).items()}

    @classmethod
    def list(cls, *, eventhouse: Optional[str] = None, database: Optional[str] = None, credential=None,
             **fabric_hooks) -> List[Dict[str, Any]]:
        """The search tables saved in a KQL database: name, source table, key, text column, saved time."""
        envo = env_options().get("target", {})
        endpoint = eventhouse or envo.get("eventhouse")
        db = database or envo.get("database")
        if not endpoint or not db:
            raise ValueError("pass eventhouse= and database= (or env FVS_EVENTHOUSE / FVS_DATABASE)")
        if not fabric_hooks.get("fabric_connection"):
            _kusto_scope(endpoint, fabric_hooks)
        if credential is None and not fabric_hooks.get("fabric_connection"):
            credential = _credential_for(DEFAULT_OPTIONS["auth"])
        from .documents.indexes import SearchIndexClient
        ic = SearchIndexClient(endpoint, credential, database=db, audience=fabric_hooks.get("fabric_kusto_audience"),
                               fabric_connection=fabric_hooks.get("fabric_connection"))
        return sorted(({"name": r["name"], "table": r["definition"].get("table"), "key": r["definition"].get("key"),
                        "text": r["definition"].get("text"), "source_type": r["definition"]["options"]["source"]["type"],
                        "saved_at": r["definition"].get("saved_at")} for r in ic._reg.get(SPEC_KIND)),
                      key=lambda d: d["name"])

    def _spec(self) -> Dict[str, Any]:
        import datetime as _dt
        from .. import __version__ as _v  # noqa: WPS433
        opts = copy.deepcopy(self.opts)
        opts["auth"] = copy.deepcopy(DEFAULT_OPTIONS["auth"])   # identity is per caller, never saved
        return {"format": SPEC_FORMAT, "table": self.table, "key": self.key, "text": self.text, "title": self.title,
                "filters": self.filters, "columns": self.columns, "searchable": self.searchable, "options": opts,
                "package_version": _v, "environment": os.environ.get(ENV_NAME_ENV),
                "source_location": self._source_location(),
                "saved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}

    def _source_location(self) -> Optional[str]:
        """Where the source rows come from, resolved: used to tell two builds of one index name apart."""
        s = self.opts["source"]
        if "fabric_records" in self._hooks:
            return f"inline:{self.table}"
        if s["type"] == "eventhouse":
            return f"eventhouse:{self.endpoint.rstrip('/').lower()}/{self.database}/{self.table}"
        try:
            ws, lh = self._lakehouse_ids()
        except ValueError:
            return None
        return f"lakehouse:{ws}/{lh}/{self.table}"

    def _identity(self) -> Dict[str, Any]:
        return {"table": self.table, "key": self.key, "text": self.text, "source_type": self.opts["source"]["type"],
                "source_location": self._source_location(), "environment": os.environ.get(ENV_NAME_ENV)}

    @staticmethod
    def _conflicts(saved: Dict[str, Any], mine: Dict[str, Any]) -> List[str]:
        """Fields where a saved definition (or claim) differs from this build. environment and
        source_location are compared only when both sides know them (definitions saved by older
        versions do not)."""
        out = []
        for k in ("table", "key", "text"):
            if saved.get(k) != mine.get(k):
                out.append(k)
        st = saved.get("source_type") or (saved.get("options") or {}).get("source", {}).get("type")
        if st and st != mine["source_type"]:
            out.append("source_type")
        for k in ("environment", "source_location"):
            if saved.get(k) and mine.get(k) and saved[k] != mine[k]:
                out.append(k)
        return out

    def _claim_build(self):
        """Record a build claim in the registry and check that this build's claim is the earliest live
        one (in the order the Eventhouse committed them). A build that loses gives up its claim and
        raises, so two builds that start together cannot both write the same index."""
        import contextlib
        import datetime as _dt
        import uuid
        reg, name = self.index_client._reg, self.names["index"]
        owner, mine = uuid.uuid4().hex, self._identity()
        now = _dt.datetime.now(_dt.timezone.utc)

        def put(released: bool):
            reg.put(CLAIM_KIND, name, {"owner": owner, "identity": mine, "released": released,
                                       "expires_at": (now + _dt.timedelta(minutes=BUILD_CLAIM_MINUTES)).isoformat()})

        put(False)
        latest: Dict[str, dict] = {}
        for r in reg.history(CLAIM_KIND, name):
            d = r["definition"]
            latest.pop(d.get("owner"), None)
            latest[d.get("owner")] = d              # dict keeps first-claim order; re-insert keeps latest state
        live = []
        for d in latest.values():
            try:
                exp = _dt.datetime.fromisoformat(str(d.get("expires_at")))
            except ValueError:
                continue
            if not d.get("released") and exp > _dt.datetime.now(_dt.timezone.utc):
                live.append(d)
        first = live[0] if live else None
        if first is not None and first.get("owner") != owner:
            put(True)
            diff = self._conflicts(first.get("identity") or {}, mine)
            raise RuntimeError(f"another build of index {name!r} is running (started first"
                               + (f"; it differs in {diff}" if diff else "") + "). Wait for it to finish, or "
                               f"for its claim to expire after {BUILD_CLAIM_MINUTES} minutes.")

        @contextlib.contextmanager
        def held():
            try:
                yield
            finally:
                put(True)
        return held()

    def save(self) -> Dict[str, Any]:
        """Save this search table's definition (table, columns, options except auth) in the Eventhouse so
        SearchTable.open(name) works anywhere. build() does this for you; call it after opening with
        overrides you want to keep (e.g. new re-index thresholds or reranker settings)."""
        spec = self._spec()
        self.index_client._reg.put(SPEC_KIND, self.names["index"], spec)
        self._spec_saved = True
        return spec

    def _ensure_spec(self) -> None:
        if getattr(self, "_spec_saved", False):
            return
        if not self.index_client._reg.get(SPEC_KIND, self.names["index"]):
            self.save()                     # built before open() existed: save it on first refresh
        self._spec_saved = True

    # ------------------------------------------------------------------ plumbing (lazy)
    @property
    def credential(self):
        if self._cred is None and not self._hooks.get("fabric_connection"):
            self._cred = self._make_credential()
        return self._cred

    def _make_credential(self):
        return _credential_for(self.opts["auth"])

    @property
    def index_client(self):
        """The AI Search-style SearchIndexClient (advanced use)."""
        if self._ic is None:
            from .documents.indexes import SearchIndexClient
            self._ic = SearchIndexClient._from_profile(
                self._preview_enabled, self.endpoint, self.credential, database=self.database,
                audience=self._hooks.get("fabric_kusto_audience"), fabric_connection=self._hooks.get("fabric_connection"))
        return self._ic

    @property
    def indexer_client(self):
        """The AI Search-style SearchIndexerClient (advanced use)."""
        if self._ixc is None:
            from .documents.indexes import SearchIndexerClient
            self._ixc = SearchIndexerClient._from_profile(
                self._preview_enabled, self.endpoint, self.credential, database=self.database,
                audience=self._hooks.get("fabric_kusto_audience"),
                fabric_connection=self._hooks.get("fabric_connection"),
                fabric_search_client_factory=(lambda name: self.client) if self._hooks.get("fabric_engine_factory") else None,
                fabric_embedder=self._hooks.get("fabric_embedder"),
                fabric_delta_reader=self._hooks.get("fabric_delta_reader"),
                fabric_embedding_cache=self._hooks.get("fabric_embedding_cache"))
        return self._ixc

    @property
    def client(self):
        """The AI Search-style SearchClient for this index (advanced use: paging, facets, ...)."""
        if self._client is None:
            from .documents import SearchClient
            kw = {}
            if self._hooks.get("fabric_engine_factory"):
                kw["fabric_engine"] = self._hooks["fabric_engine_factory"](self._search_index())
            if self._hooks.get("vectorizer"):
                kw["vectorizer"] = self._hooks["vectorizer"]
            if (reranker := self._hooks.get("reranker")) is not None:
                kw["reranker"] = reranker
            self._client = SearchClient._from_profile(
                self._preview_enabled, self.endpoint, self.names["index"], self.credential, database=self.database,
                audience=self._hooks.get("fabric_kusto_audience"), **kw)
        return self._client

    # ------------------------------------------------------------------ source facts
    def _lakehouse_ids(self):
        s = self.opts["source"]
        ctx = _notebook_context()
        ws = s["workspace"] or ctx.get("currentWorkspaceId")
        lh = s["lakehouse"] or ctx.get("defaultLakehouseId")
        if not ws or not lh:
            raise ValueError("which Lakehouse? set options source.workspace and source.lakehouse, or run in a Fabric "
                             "notebook with a default lakehouse attached")
        return ws, lh

    def column_types(self) -> Dict[str, str]:
        """Edm type per selected column: options 'types', else the table schema, else Edm.String."""
        if self._types is not None:
            return self._types
        found: Dict[str, str] = {}
        if self.opts["source"]["type"] == "lakehouse":
            sp = _spark()
            if sp is not None:
                try:
                    for f in sp.table(self.table).schema.fields:
                        found[f.name] = _SPARK_EDM.get(f.dataType.simpleString(), "Edm.String")
                except Exception as e:  # noqa: BLE001
                    warnings.warn(f"could not read the schema of {self.table}: {e}; filter columns default to strings")
        else:
            try:
                conn = self._hooks.get("fabric_connection") or self.index_client._conn
                from .documents._kql import q
                rows = conn.query(f"{q(self.table)} | getschema | project ColumnName, ColumnType",
                                  credential=self.credential)[0]
                found = {r["ColumnName"]: _KQL_EDM.get(str(r["ColumnType"]).lower(), "Edm.String") for r in rows}
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"could not read the schema of {self.table}: {e}; filter columns default to strings")
        cols = [self.key, self.text] + ([self.title] if self.title else []) + self.filters + self.columns + self.searchable
        missing = [c for c in cols if found and c not in found]
        if missing:
            raise ValueError(f"columns not in {self.table}: {missing}")
        self._types = {c: self.opts["types"].get(c) or found.get(c) or "Edm.String" for c in cols}
        return self._types

    # ------------------------------------------------------------------ definitions
    def search_index(self):
        """The generated SearchIndex definition."""
        return self._search_index(provisioning=True)

    def _search_index(self, *, provisioning=False):
        from .documents.indexes import models as M
        params = self._reranker_params() if self.opts["search"]["semantic"] else None
        if provisioning and params is not None:
            self._check_generated_reranker(params)
        o, n, t = self.opts, self.names, self.column_types()
        chunk = bool(o["chunking"]["enabled"])
        F = self.field_of
        fields = [M.SimpleField(name=n["key_field"], type=M.SearchFieldDataType.String, key=True, filterable=True)]
        if chunk:
            fields.append(M.SimpleField(name=n["parent_field"], type=M.SearchFieldDataType.String, filterable=True))
        if self.title:
            fields.append(M.SearchableField(name=F[self.title]))
        fields.append(M.SearchableField(name=n["text_field"]))
        for c in self.searchable:
            fields.append(M.SearchableField(name=F[c]))
        for c in self.filters:
            coll = t[c].startswith("Collection")
            fields.append(M.SimpleField(name=F[c], type=t[c], filterable=True, facetable=True, sortable=not coll))
        for c in self.columns:
            fields.append(M.SimpleField(name=F[c], type=t[c]))
        e = o["embedding"]
        fields.append(M.SearchField(name=n["vector_field"],
                                    type=M.SearchFieldDataType.Collection(M.SearchFieldDataType.Single),
                                    searchable=True, vector_search_dimensions=int(e["dimensions"]),
                                    vector_search_profile_name=n["vector_profile"]))
        metric = {"cosine": M.VectorSearchAlgorithmMetric.COSINE, "euclidean": M.VectorSearchAlgorithmMetric.EUCLIDEAN,
                  "dotProduct": M.VectorSearchAlgorithmMetric.DOT_PRODUCT}[o["vector"]["metric"]]
        vs = M.VectorSearch(
            algorithms=[M.IvfEmeansAlgorithmConfiguration(name=n["algorithm"], parameters=M.IvfEmeansParameters(
                metric=metric, build_effort=o["vector"]["build_effort"], search_effort=o["vector"]["search_effort"]))],
            profiles=[M.VectorSearchProfile(name=n["vector_profile"], algorithm_configuration_name=n["algorithm"],
                                            vectorizer_name=n["vectorizer"])],
            vectorizers=[M.AzureOpenAIVectorizer(vectorizer_name=n["vectorizer"], parameters=M.AzureOpenAIVectorizerParameters(
                resource_url=self._embedding_endpoint(), deployment_name=e["deployment"],
                model_name=e["model"] or e["deployment"], dimensions=int(e["dimensions"])))])
        sem = None
        if o["search"]["semantic"]:
            sem = M.SemanticSearch(configurations=[M.SemanticConfiguration(
                name=n["semantic_config"],
                prioritized_fields=M.SemanticPrioritizedFields(
                    title_field=M.SemanticField(field_name=F[self.title]) if self.title else None,
                    content_fields=[M.SemanticField(field_name=n["text_field"])]),
                fabric_reranker=params)], default_configuration_name=n["semantic_config"])
        return M.SearchIndex(name=n["index"], fields=fields, vector_search=vs, semantic_search=sem,
                             description=f"Generated by fabric_vecsearch.preview.simple from {self.table}")

    def _embedding_endpoint(self) -> str:
        ep = self.opts["embedding"]["endpoint"] or os.environ.get("FVS_AOAI_ENDPOINT")
        if not ep:
            raise ValueError("which embedding model endpoint? set options embedding.endpoint "
                             "(https://<resource>.openai.azure.com) or env FVS_AOAI_ENDPOINT")
        return ep

    def _reranker_params(self):
        from .documents.indexes.models import FabricRerankerParameters
        r = self.opts["reranker"]
        # Binding an existing local target is not provisioning it. Keep dormant settings as
        # metadata so a later semantic request can validate them against the bound definition.
        def integer_option(key):
            value = r[key]
            try:
                return None if value is None else int(value)
            except (ValueError, TypeError, OverflowError):
                return value  # let the selected reranker reject malformed metadata

        fields = dict(kind=r["kind"], window=integer_option("window"), cache_size=integer_option("cache_size"),
                      api_version="2024-10-21")
        if r["kind"] == "onnxCrossEncoder":
            fields.update(model_path=r["model_path"], tokenizer_path=r["tokenizer_path"])
        elif r["kind"] == "webApi":
            fields.update(url=r["url"])
        elif r["kind"] == "azureOpenAIChat":
            fields.update(resource_url=r["endpoint"] or self.opts["embedding"]["endpoint"]
                          or os.environ.get("FVS_AOAI_ENDPOINT"), deployment_name=r["deployment"])
        return FabricRerankerParameters.from_dict(dict(_type="FabricRerankerParameters", **fields))

    def _check_generated_reranker(self, params):
        if (override := self._hooks.get("reranker")) is not None:
            from .documents._rerank import as_reranker
            as_reranker(override)
            return
        from .documents._ai import SemanticReranker
        if params.kind == "webApi" and not params.url:
            raise ValueError("reranker.kind=webApi needs reranker.url")
        SemanticReranker.check_parameters(params)

    def _data_source(self):
        from .documents.indexes import models as M
        s, n = self.opts["source"], self.names
        kw: Dict[str, Any] = {}
        if s["change_column"]:
            kw["data_change_detection_policy"] = M.HighWaterMarkChangeDetectionPolicy(
                high_water_mark_column_name=s["change_column"])
        if s["delete_column"]:
            kw["data_deletion_detection_policy"] = M.SoftDeleteColumnDeletionDetectionPolicy(
                soft_delete_column_name=s["delete_column"], soft_delete_marker_value=str(s["delete_marker"]))
        if "fabric_records" in self._hooks:                       # tests and demos: rows passed in code
            return M.SearchIndexerDataSourceConnection(name=n["data_source"], type="fabricInline",
                                                       fabric_records=self._hooks["fabric_records"], **kw)
        if s["type"] == "lakehouse":
            ws, lh = self._lakehouse_ids()
            return M.SearchIndexerDataSourceConnection(
                name=n["data_source"], type="fabricLakehouseTable", connection_string=f"workspace={ws};item={lh}",
                container=M.SearchIndexerDataContainer(name=self.table), **kw)
        return M.SearchIndexerDataSourceConnection(
            name=n["data_source"], type="fabricEventhouseTable",
            connection_string=f"{self.endpoint};database={self.database}",
            container=M.SearchIndexerDataContainer(name=self.table, query=s["where"]), **kw)

    def _skillset(self):
        from .documents.indexes import models as M
        o, n, F = self.opts, self.names, self.field_of
        e, ep = o["embedding"], self._embedding_endpoint()
        text_src = f"/document/{n['text_field']}"
        if not o["chunking"]["enabled"]:
            return M.SearchIndexerSkillset(name=n["skillset"], skills=[M.AzureOpenAIEmbeddingSkill(
                context="/document", resource_url=ep, deployment_name=e["deployment"], model_name=e["model"],
                dimensions=int(e["dimensions"]),
                inputs=[M.InputFieldMappingEntry(name="text", source=text_src)],
                outputs=[M.OutputFieldMappingEntry(name="embedding", target_name=n["vector_field"])])])
        c = o["chunking"]
        mappings = [M.InputFieldMappingEntry(name=n["text_field"], source="/document/pages/*"),
                    M.InputFieldMappingEntry(name=n["vector_field"], source="/document/pages/*/vector")]
        for col in ([self.title] if self.title else []) + self.searchable + self.filters + self.columns:
            mappings.append(M.InputFieldMappingEntry(name=F[col], source=f"/document/{F[col]}"))
        return M.SearchIndexerSkillset(
            name=n["skillset"],
            skills=[M.SplitSkill(inputs=[M.InputFieldMappingEntry(name="text", source=text_src)],
                                 outputs=[M.OutputFieldMappingEntry(name="textItems", target_name="pages")],
                                 maximum_page_length=int(c["max_chars"]), page_overlap_length=int(c["overlap"])),
                    M.AzureOpenAIEmbeddingSkill(
                        context="/document/pages/*", resource_url=ep, deployment_name=e["deployment"],
                        model_name=e["model"], dimensions=int(e["dimensions"]),
                        inputs=[M.InputFieldMappingEntry(name="text", source="/document/pages/*")],
                        outputs=[M.OutputFieldMappingEntry(name="embedding", target_name="vector")])],
            index_projection=M.SearchIndexerIndexProjection(selectors=[M.SearchIndexerIndexProjectionSelector(
                target_index_name=n["index"], parent_key_field_name=n["parent_field"],
                source_context="/document/pages/*", mappings=mappings)]))

    def _indexer(self):
        from .documents.indexes import models as M
        n, F = self.names, self.field_of
        chunk = bool(self.opts["chunking"]["enabled"])
        # chunked: the row key becomes the parent key; the projection fills chunk_id and the parent field
        fm = [M.FieldMapping(source_field_name=self.key, target_field_name=n["key_field"]),
              M.FieldMapping(source_field_name=self.text, target_field_name=n["text_field"])]
        for c in ([self.title] if self.title else []) + self.searchable + self.filters + self.columns:
            fm.append(M.FieldMapping(source_field_name=c, target_field_name=F[c]))
        out = [] if chunk else [M.FieldMapping(source_field_name=f"/document/{n['vector_field']}",
                                               target_field_name=n["vector_field"])]
        cache = (M.SearchIndexerCache(enable_reprocessing=True, fabric_table=n["embedding_cache"])
                 if self.opts["embedding"]["reuse_unchanged"] else None)
        return M.SearchIndexer(name=n["indexer"], target_index_name=n["index"], data_source_name=n["data_source"],
                               skillset_name=n["skillset"], field_mappings=fm, output_field_mappings=out, cache=cache)

    # ------------------------------------------------------------------ vector index (e-means IVF)
    def _vector_manager(self):
        if "vector_manager" in self._hooks:
            return self._hooks["vector_manager"]
        sp = _spark()
        if sp is None:
            return None
        from fabric_vecindex import IndexConfig, ReindexPolicy
        from fabric_vecindex.manager import VectorIndexManager
        from fabric_vecindex.stores.eventhouse import EventhouseStore
        from .documents._destinations import approved_kusto_hosts
        from .documents.credentials import KUSTO_SCOPE
        o = self.opts
        metric = "euclidean" if o["vector"]["metric"] == "euclidean" else "cosine"
        generic = _kusto_scope(self.endpoint, self._hooks) == KUSTO_SCOPE
        store = EventhouseStore(sp, self.endpoint, self.database, self.names["index"], self.names["key_field"],
                                self.names["vector_field"], metric=metric, trusted_hosts=approved_kusto_hosts(),
                                token_audience="kusto" if generic else None, allow_generic_kusto_audience=generic)
        store.setup()
        i = o["index"]
        cfg = IndexConfig(metric=metric, build_effort=o["vector"]["build_effort"],
                          search_effort=o["vector"]["search_effort"], warm_start=True)
        pol = ReindexPolicy(mode=i["policy"], mse_ratio_max=i["mse_ratio_max"],
                            new_rows_fraction_max=i["new_rows_fraction_max"], recall_min=i["recall_min"],
                            imbalance_max=i["imbalance_max"], max_index_age_days=i["max_index_age_days"],
                            min_hours_between_reindex=i["min_hours_between_reindex"])
        return VectorIndexManager(store, cfg, pol)

    def _vector_step(self, full: bool, reason: str = "simple.build") -> Dict[str, Any]:
        mode = self.opts["index"]["train"]
        if mode == "never":
            return {"status": "skipped", "reason": "index.train=never: searches use an exact scan"}
        mgr = self._vector_manager()
        if mgr is None:
            if mode == "always":
                raise RuntimeError("index.train=always needs Spark (run in a Fabric notebook)")
            return {"status": "skipped", "reason": "no Spark session: searches use an exact scan until build() or "
                                                   "refresh() runs in a Fabric notebook"}
        if full or mgr.store.read_state() is None:
            st = mgr.full_index(reason=reason)
            return {"status": "trained", "state": json.loads(st.to_json()) if hasattr(st, "to_json") else st}
        return {"status": "maintained", "result": mgr.maintain()}

    # ------------------------------------------------------------------ public API
    def build(self, *, rebuild: bool = False, reembed: bool = False) -> Dict[str, Any]:
        """Create (or update) the index, data source, skillset and indexer; embed every row; train the
        e-means vector index. rebuild=True re-reads every row and retrains from scratch; with
        embedding.reuse_unchanged (default) only text that changed, or every chunk after an embedding
        model change, is sent to the model. reembed=True switches to a fresh cache generation."""
        self._require_refresh_support(provision_index=True)
        with self._claim_build():
            return self._build(rebuild, reembed)

    def _build(self, rebuild: bool, reembed: bool) -> Dict[str, Any]:
        prev = self.index_client._reg.get(SPEC_KIND, self.names["index"])
        if prev:
            p = prev[0]["definition"]
            diff = self._conflicts(p, self._identity())
            if diff:
                raise ValueError(
                    f"index {self.names['index']!r} already belongs to another search table (table {p.get('table')!r}, "
                    f"key {p.get('key')!r}, text {p.get('text')!r}, environment {p.get('environment')!r}, source "
                    f"{p.get('source_location')!r}); it differs in {diff}. For a second index set options "
                    f"target.index_suffix (e.g. \"summary\") or target.index_name, or env FVS_INDEX_SUFFIX / "
                    f"FVS_<ALIAS>_INDEX_SUFFIX; or use a separate database per environment.")
        idx = self.search_index()
        self.index_client.create_or_update_index(idx)
        ixc = self.indexer_client
        ds = ixc.create_or_update_data_source_connection(self._data_source())
        sk = ixc.create_or_update_skillset(self._skillset())
        ix = ixc.create_or_update_indexer(self._indexer())
        if rebuild or reembed:
            ixc.reset_indexer(self.names["indexer"], fabric_clear_cache=reembed)
        self.save()
        run = self._run_indexer(ix, ds, sk, reset=rebuild or reembed)
        vector = self._vector_step(full=True) if run["status"] == "success" else {"status": "skipped"}
        return {"names": dict(self.names), "indexer": run, "vector_index": vector}

    def refresh(self) -> Dict[str, Any]:
        """Index new, changed and soft-deleted rows, then keep the vector index healthy (adds new vectors to
        their clusters; re-trains when the admin thresholds in options 'index' are crossed). Schedule this."""
        self._require_refresh_support()
        ixc = self.indexer_client
        self._ensure_spec()
        # re-apply the pipeline definitions (idempotent): option changes such as a new change_column apply
        ds = ixc.create_or_update_data_source_connection(self._data_source())
        sk = ixc.create_or_update_skillset(self._skillset())
        ix = ixc.create_or_update_indexer(self._indexer())
        run = self._run_indexer(ix, ds, sk)
        vector = self._vector_step(full=False) if run["status"] == "success" else {"status": "skipped"}
        return {"names": dict(self.names), "indexer": run, "vector_index": vector}

    def _require_refresh_support(self, *, provision_index=False):
        if self._client is not None:
            check_pipeline_target(self._client._rt.engine)
        if not self._hooks.get("fabric_engine_factory"):
            raise PreviewFeatureNotAvailable("SearchTable build/refresh to direct Eventhouse", 2,
                                             "The indexer needs atomic document and keyword replacement.")
        require_preview("sdk_indexer_pipeline", enabled=self._preview_enabled)
        if provision_index and self.opts["search"]["semantic"]:
            self._check_generated_reranker(self._reranker_params())
        if self._client is None:
            check_pipeline_target(self.client._rt.engine)

    def reindex(self) -> Dict[str, Any]:
        """Retrain the e-means vector index now on the vectors already stored: no rows re-read, no
        re-embedding (no Azure OpenAI cost). Use when an admin wants to retrain outside the automatic
        thresholds. To change the embedding model or chunking use build(rebuild=True) instead."""
        return {"names": dict(self.names), "vector_index": self._vector_step(full=True, reason="simple.reindex")}

    def _run_indexer(self, ix, ds, sk, *, reset=False) -> Dict[str, Any]:
        run = self.indexer_client._run_pipeline(ix, reset=reset, data_source=ds, skillset=sk)
        from .documents.indexes.models import IndexerExecutionResult
        r = IndexerExecutionResult(**run)
        out = {"status": r.status, "rows": r.item_count, "failed": r.failed_item_count,
               "embeddings_created": getattr(r, "fabric_embeddings_created", 0) or 0,
               "embeddings_reused": getattr(r, "fabric_embeddings_reused", 0) or 0}
        if r.failed_item_count:
            out["first_errors"] = [getattr(e, "error_message", None) or (e.get("message") if isinstance(e, dict) else str(e))
                                   for e in (r.errors or [])[:5]]
        return out

    def search(self, query: str, *, top: Optional[int] = None, filter: Optional[str] = None,  # noqa: A002
               select: Optional[Sequence[str]] = None, mode: Optional[str] = None,
               semantic: Optional[bool] = None, skip: int = 0, **search_kwargs) -> List[Dict[str, Any]]:
        """Search in plain words. Returns a list of dicts: your columns plus 'score' (and 'reranker_score'
        when semantic). Filters use OData on your column names, e.g. "category eq 'faq' and year ge 2024".
        Any other azure.search.documents search() keyword can be passed through."""
        return list(self.search_iter(query, top=top, filter=filter, select=select, mode=mode, semantic=semantic,
                                     skip=skip, **search_kwargs))

    def search_iter(self, query: str, *, top: Optional[int] = None, filter: Optional[str] = None,  # noqa: A002
                    select: Optional[Sequence[str]] = None, mode: Optional[str] = None,
                    semantic: Optional[bool] = None, skip: int = 0, **search_kwargs) -> Iterable[Dict[str, Any]]:
        from .documents.models import QueryType, VectorizableTextQuery
        o, n = self.opts, self.names
        mode = mode or o["search"]["mode"]
        if mode not in ("hybrid", "vector", "keyword"):
            raise ValueError("mode must be hybrid | vector | keyword")
        semantic = o["search"]["semantic"] if semantic is None else semantic
        # A direct client's stored definition is authoritative; only a lazy factory
        # receives the generated definition from this facade.
        generated = self._client is None and self._hooks.get("fabric_engine_factory")
        top = int(top or o["search"]["top"])
        collapse = bool(o["chunking"]["enabled"] and o["search"]["collapse"])
        # collapsing chunks to rows needs a deeper candidate list; rows beyond it are not returned
        fetch = min(1000, (top + skip) * 4) if collapse else top
        kw: Dict[str, Any] = dict(top=fetch, skip=None if collapse else (skip or None), filter=filter)
        if mode in ("hybrid", "vector"):
            kw["vector_queries"] = [VectorizableTextQuery(text=query, k_nearest_neighbors=max(int(o["vector"]["k"]), fetch + skip),
                                                          fields=n["vector_field"])]
        if semantic:
            kw["query_type"] = "semantic"
        sel = list(select) if select else (o["search"]["select"] or self._default_select())
        kw["select"] = [self.field_of.get(c, c) for c in sel]
        if collapse and n["parent_field"] not in kw["select"]:
            kw["select"].append(n["parent_field"])
        kw.update(search_kwargs)
        semantic = QueryType(kw.get("query_type") or "simple") == QueryType.SEMANTIC
        if generated:
            from .documents._plan_builder import order_clauses
            order_clauses(kw.get("order_by"), search=True)
            if semantic:
                if not o["search"]["semantic"]:
                    raise ValueError("semantic ranking is off for this index (options search.semantic=false)")
                if kw.get("semantic_configuration_name") not in (None, "", n["semantic_config"]):
                    raise ValueError("query_type='semantic' needs a semantic configuration on the index")
                self._check_generated_reranker(self._reranker_params())
            require_search_preview(kw, enabled=self._preview_enabled)
        text = query if mode in ("hybrid", "keyword") else None
        back = {v: k for k, v in self.field_of.items()}
        seen, skipped, given = set(), 0, 0
        for r in self.client.search(text, **{k: v for k, v in kw.items() if v is not None}):
            if collapse:
                pk = r.get(n["parent_field"])
                if pk in seen:
                    continue
                seen.add(pk)
                if skipped < skip:
                    skipped += 1
                    continue
                if given >= top:
                    return
                given += 1
            hit = {back.get(k, k): v for k, v in r.items() if not k.startswith("@search.")}
            if collapse and select and self.key not in select:
                hit.pop(self.key, None)
            if n["text_field"] in hit and self.text not in hit:
                hit[self.text] = hit.pop(n["text_field"])
            hit["score"] = r.get("@search.score")
            if semantic:
                hit["reranker_score"] = r.get("@search.reranker_score")
            yield hit

    def _default_select(self) -> List[str]:
        n = self.names
        out = [n["key_field"]] + ([n["parent_field"]] if n["parent_field"] else [])
        out += [self.field_of[c] for c in ([self.title] if self.title else [])]
        out += [n["text_field"]] + [self.field_of[c] for c in self.searchable + self.filters + self.columns]
        return list(dict.fromkeys(out))

    def describe(self) -> Dict[str, Any]:
        """Generated names, field mapping and the resolved options (secrets are never stored)."""
        return {"alias": self.alias, "environment": os.environ.get(ENV_NAME_ENV), "source_table": self.table, "source_type": self.opts["source"]["type"], "eventhouse": self.endpoint,
                "database": self.database, "names": dict(self.names),
                "fields": {c: (self.names["text_field"] if c == self.text else
                               (self.names["parent_field"] or self.names["key_field"]) if c == self.key else self.field_of[c])
                           for c in self.field_of},
                "options": copy.deepcopy(self.opts)}

    def delete(self, *, drop_index_table: bool = False) -> None:
        """Remove the indexer, skillset, data source and index definitions, leaving tables intact."""
        _reject_table_drop(drop_index_table)
        ixc, n = self.indexer_client, self.names
        for fn, name in ((ixc.delete_indexer, n["indexer"]), (ixc.delete_skillset, n["skillset"]),
                         (ixc.delete_data_source_connection, n["data_source"])):
            try:
                fn(name)
            except Exception:  # noqa: BLE001 - already gone
                pass
        self.index_client.delete_index(n["index"])
        if self.index_client._reg.get(SPEC_KIND, n["index"]):
            self.index_client._reg.put(SPEC_KIND, n["index"], {}, deleted=True)
        self._spec_saved = False

    def __repr__(self) -> str:
        return f"SearchTable({self.table!r} -> index {self.names['index']!r})"
