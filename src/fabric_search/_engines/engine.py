"""Execution engines behind the SDK clients.

EventhouseEngine  direct to an Eventhouse KQL database (fastest; one query per search,
                  one small lookup per extra page). Used for Eventhouse indexes, and for
                  Lakehouse indexes exposed through an accelerated OneLake shortcut.
EndpointEngine    any HTTP endpoint that speaks the Azure AI Search REST shape for
                  docs/search, docs/index, docs/$count and docs/{key}: the reference
                  server in fabric_search._server (Lakehouse hosting).
LocalEngine       in-process, pandas + the preview in-memory backend. Tests, notebooks,
                  and the engine inside the reference server.
"""
from __future__ import annotations

import json
import math
import threading
import time
import uuid
from copy import deepcopy
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .generation import IncompatibleGeneration, indexed_core
from ..exceptions import HttpResponseError, PreviewFeatureNotAvailable, ResourceNotFoundError, missing_table
from .._query.fields import retrievable_leaf
from .kql import (Names, _SEARCH_DOC_RESERVED, _doc_columns, avg_len_query, build_search, count_query,
                  data_key_record_query, data_key_versions_query, fetch_query, prepare_search_filters, q,
                  registry_get, s, sample_query, state_query)
from .._query.plan import Plan, RankedResult, order_hits
from ..indexes.models import SearchIndex
from ..models import IndexingResult

INGEST_MAX_BYTES = 3_500_000   # streaming ingestion accepts up to 4 MB per request
INGEST_MAX_DOCS = 1000


def _now() -> float:
    return time.perf_counter()


def _ms(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 2)


def _jsonable(v):
    if isinstance(v, datetime):
        v = v if v.tzinfo else v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(v, date):
        return v.isoformat()
    return v


def hidden_columns(index: SearchIndex) -> List[Tuple[str, str]]:
    """(column, KQL type) the SDK maintains next to the index fields (never returned)."""
    from .._query.analysis import hidden_text_column, leaf_text_fields, needs_hidden_column
    from .._query.quantization import code_column, scale_column, spec_for
    cols = []
    for path, f, inside in leaf_text_fields(index):
        if needs_hidden_column(f, inside):
            cols.append((hidden_text_column(path), "string"))
    for f in index.vector_fields():
        spec = spec_for(index.profile_for(f)[3])
        if spec is not None:
            cols.append((code_column(f.name), "dynamic"))
            if spec.kind == "scalar":
                cols.append((scale_column(f.name), "real"))
    return cols


def _check_complex(f, v):
    if v is None:
        return
    coll = f.type.startswith("Collection(")
    if coll and not isinstance(v, list):
        raise ValueError(f"{f.name}: expected a list of objects")
    for item in (v if coll else [v]):
        if not isinstance(item, dict):
            raise ValueError(f"{f.name}: complex values must be objects")
        known = {s.name: s for s in f.fields}
        bad = [k for k in item if k not in known]
        if bad:
            raise ValueError(f"{f.name}: unknown sub-fields {bad}")
        for k, sv in item.items():
            if known[k].fields:
                _check_complex(known[k], sv)


def _prepare_vector(index, field, value, *, normalize=True):
    from .._query.ai import l2_normalize

    values = [float(x) for x in value]
    if len(values) != field.vector_search_dimensions:
        raise ValueError(f"{field.name}: expected {field.vector_search_dimensions} dimensions, got {len(values)}")
    if not all(math.isfinite(x) for x in values):
        raise ValueError(f"{field.name}: vector must be finite")
    _, algo, _, comp = index.profile_for(field)
    metric = str(_val(getattr(getattr(algo, "parameters", None), "metric", "cosine")))
    if normalize and metric == "cosine":
        values = l2_normalize(values)
    return values, metric, comp


def prepare_document(index: SearchIndex, doc: Dict[str, Any], normalize: bool = True, cipher=None) -> Dict[str, Any]:
    """Validate and convert one document: known fields only, key present, vector dims checked,
    cosine vectors L2-normalised client-side, complex values checked, hidden analyzed text and
    quantized codes computed (tier 2), retrievable-only fields encrypted (tier 4, CMK)."""
    from .._query.analysis import (field_analyzers, hidden_text_column, leaf_text_fields, needs_hidden_column,
                                   values_at)
    from .._query.quantization import code_column, encode, scale_column, spec_for
    key = index.key_field.name
    if doc.get(key) in (None, ""):
        raise ValueError(f"document is missing its key field {key!r}")
    known = {f.name: f for f in index.fields}
    unknown = [k for k in doc if k not in known and not k.startswith("@search.") and not k.startswith("fvs_")]
    if unknown:
        raise ValueError(f"unknown fields {unknown}; the index has {sorted(known)}")
    out = {}
    for k, v in doc.items():
        if k.startswith("@search.") or k.startswith("fvs_"):
            continue
        f = known[k]
        if f.fields:
            _check_complex(f, v)
        if f.is_vector and v is not None:
            v, metric, comp = _prepare_vector(index, f, v, normalize=normalize)
            spec = spec_for(comp)
            if spec is not None:
                codes, scale = encode(v, spec, metric)
                out[code_column(k)] = codes
                if spec.kind == "scalar":
                    out[scale_column(k)] = scale
                if spec.discard_originals:
                    v = None
        out[k] = _jsonable(v)
    for path, f, inside in leaf_text_fields(index):
        if needs_hidden_column(f, inside) and path.split("/")[0] in doc:
            ia, _ = field_analyzers(index, f)
            out[hidden_text_column(path)] = " ".join(t for s in values_at(doc, path) for t in ia.terms(s))
    out[key] = str(out[key])
    if cipher is not None:
        out = cipher.encrypt_doc(out)
    return out


def _val(x):
    return getattr(x, "value", x)


def _batches(records: List[dict]):
    batch, size = [], 0
    for r in records:
        n = len(json.dumps(r, separators=(",", ":"), default=str)) + 1
        if batch and (size + n > INGEST_MAX_BYTES or len(batch) >= INGEST_MAX_DOCS):
            yield batch
            batch, size = [], 0
        batch.append(r)
        size += n
    if batch:
        yield batch


class _TTLCache:
    def __init__(self):
        self.d, self.lock = {}, threading.Lock()

    def get(self, k, ttl):
        v = self.d.get(k)
        if v and time.time() - v[0] < ttl:
            return v[1], True
        return None, False

    def put(self, k, val):
        with self.lock:
            self.d[k] = (time.time(), val)

    def drop(self, k=None):
        with self.lock:
            if k is None:
                self.d.clear()
            else:
                self.d.pop(k, None)


def _text_match(index, synonym_maps):
    from .._query.lucene import compile_query

    def match(doc, query, fields, qtype, mode):
        return compile_query(index, query, syntax=qtype, mode=mode, fields=fields or None,
                             synonym_maps=synonym_maps).matches(doc)
    return match


# ============================================================================ Eventhouse
class EventhouseEngine:
    supports_window = True
    server_side_ai = False
    supports_ordered_window = True

    def __init__(self, conn, index_ttl: float = 300, state_ttl: float = 30, stats_ttl: float = 3600,
                 results_cache_max_age: Optional[str] = None, key_wrapper=None, *, allow_key_initialization=False):
        self.conn = conn
        self.index_ttl, self.state_ttl, self.stats_ttl = index_ttl, state_ttl, stats_ttl
        # results_cache_max_age remains accepted for compatibility but no result cache is requested.
        self._cache = _TTLCache()
        self._pinned: Dict[str, SearchIndex] = {}
        self._cipher_lock = threading.Lock()
        self.key_wrapper = key_wrapper
        self._allow_key_initialization = allow_key_initialization is True

    # ---------------------------------------------------------------- registry
    def _reg_get(self, kind: str, name: Optional[str] = None, cred=None) -> List[dict]:
        rows = self.conn.query(registry_get(kind, name), credential=cred)[0]
        out = []
        for r in rows:
            d = r["definition"]
            out.append(json.loads(d) if isinstance(d, str) else d)
        return out

    def _read_key_rows(self, query, cred=None):
        try:
            return self.conn.query(query, credential=cred, options={"queryconsistency": "strongconsistency"})[0]
        except HttpResponseError as e:
            raise type(e)("wrapped data-key registry read failed", status_code=e.status_code,
                          request_id=e.request_id) from None

    @staticmethod
    def _key_record(rows, name):
        from .._security.encryption import DataKeyMissing
        if not rows:
            return None
        if (len(rows) != 1 or rows[0]["name"] != name or rows[0].get("deleted") is not False
                or not rows[0].get("etag")):
            raise DataKeyMissing("wrapped key registry record is deleted, ambiguous or invalid")
        d = rows[0]["definition"]
        try:
            d = json.loads(d) if isinstance(d, str) else d
        except ValueError:
            raise DataKeyMissing("malformed wrapped key registry record") from None
        if not isinstance(d, dict):
            raise DataKeyMissing("malformed wrapped key registry record")
        return d

    def _save_key_record(self, kind, name, definition):
        from .._security.encryption import DataKeyMissing
        from .kql import registry_put
        etag = str(uuid.uuid4())
        try:
            self.conn.mgmt(registry_put(kind, name, definition, etag))
        except Exception:
            pass  # A lost reply can hide a committed append. Do not retry the write or surface its body.
        for attempt in range(3):
            if attempt:
                time.sleep(0.05 * attempt)
            try:
                rows = self._read_key_rows(data_key_record_query(kind, name))
                if self._key_record(rows, name) == definition and rows[0]["etag"] == etag:
                    return
            except Exception:
                pass
        raise DataKeyMissing("wrapped data-key commit is indeterminate; reconcile original wrapped records")

    def data_keys(self, index_name: str, cred=None) -> Dict[str, dict]:
        """Every wrapped data key of an index, by key id (registry kind dataKeyVersion)."""
        from .._security.encryption import DataKeyMissing, _KEY_ID, _wrapped_record
        rows = self._read_key_rows(data_key_versions_query(index_name), cred)
        prefix = f"{index_name}/"
        out = {}
        for row in rows:
            name = row["name"]
            key_id = name[len(prefix):]
            if not name.startswith(prefix) or not _KEY_ID.fullmatch(key_id) or key_id in out:
                raise DataKeyMissing("ambiguous or invalid wrapped key inventory")
            out[key_id] = _wrapped_record(self._key_record([row], name), expected=key_id)
        return out

    # ---------------------------------------------------------------- metadata
    def pin_index(self, index: SearchIndex):
        index.permission_fields()
        self._pinned[index.name] = index

    def get_index(self, name: str, cred=None, *, use_pinned: bool = True) -> SearchIndex:
        if use_pinned and name in self._pinned:
            self._pinned[name].permission_fields()
            return self._pinned[name]
        rows = self.conn.query(registry_get("index", name), credential=cred)[0]
        if not rows:
            raise ResourceNotFoundError(f"index {name!r} not found", status_code=404)
        d = rows[0]["definition"]
        idx = SearchIndex.from_json(json.loads(d) if isinstance(d, str) else d)
        if len(rows) != 1 or rows[0]["name"] != name or idx.name != name:
            raise ValueError("index metadata does not match the requested registry resource")
        idx.e_tag = rows[0].get("etag")
        return idx

    def synonym_maps(self, index: SearchIndex, cred=None) -> Dict[str, Any]:
        from .._query.analysis import Synonyms
        names = sorted({n for f in _all_fields(index.fields) for n in (f.synonym_map_names or [])})
        out = {}
        for n in names:
            hit, ok = self._cache.get(("syn", n), self.index_ttl) if cred is None else (None, False)
            if not ok:
                defs = self._reg_get("synonymMap", n, cred)
                hit = Synonyms.parse(defs[0]["synonyms"]) if defs else None
                if cred is None:
                    self._cache.put(("syn", n), hit)
            if hit is not None:
                out[n] = hit
        return out

    def labels(self, cred=None) -> list:
        from ..indexes.models import _Model
        return [_Model.from_dict(d) for d in self._reg_get("sensitivityLabel", None, cred)]

    def cipher(self, index: SearchIndex, *, expected_key_ids=None):
        if not index.encryption_key:
            return None
        from .._security.encryption import DataKeyMissing, FieldCipher, KeyVaultKeyWrapper
        wrapper = self.key_wrapper or KeyVaultKeyWrapper(self.conn.http, self.conn.cred, index.encryption_key)

        def save_key(i, wrapped):
            if wrapped is None:
                raise PreviewFeatureNotAvailable("direct Eventhouse data-key retirement", 4,
                                                 "Retirement requires enforceable write fencing.")
            self._save_key_record("dataKeyVersion", f"{index.name}/{i}", wrapped)

        def load(kind, name):
            return self._key_record(self._read_key_rows(data_key_record_query(kind, name)), name)

        def can_initialize():
            if not self._allow_key_initialization:
                return False
            rows = self._read_key_rows(f"{q(index.table)} | count")
            if len(rows) != 1 or type(rows[0].get("Count")) is not int:
                raise DataKeyMissing("the encrypted index document count could not be confirmed")
            return rows[0]["Count"] == 0

        return FieldCipher(index, wrapper,
                           lambda: load("dataKey", index.name),
                           lambda w: self._save_key_record("dataKey", index.name, w),
                           can_create=can_initialize, load_keys=lambda: self.data_keys(index.name),
                           save_key=save_key, key_lock=self._cipher_lock, allow_retirement=False,
                           expected_key_ids=expected_key_ids,
                           load_key=lambda i: load("dataKeyVersion", f"{index.name}/{i}"))

    def names(self, index: SearchIndex, field: str) -> Names:
        vf = index.vector_fields()
        prefix = None if (vf and vf[0].name == field) else f"{index.table}_{field}_Vec"
        return Names(index.table, index.key_field.name, field, prefix)

    def state(self, index: SearchIndex, field: str, cred=None, refresh: bool = False) -> Optional[dict]:
        from dataclasses import asdict
        from .._indexing.stores.base import StaleStateError
        _, confirmed_active_state = indexed_core()

        # Reconfirm publication on every approximate search; a cache hit cannot rule out a new tie.
        names = self.names(index, field)
        try:
            rows = self.conn.query(state_query(names), credential=cred)[0]
            st = confirmed_active_state(rows, names)
        except HttpResponseError as e:
            if not missing_table(e, names.state):
                raise
            st = None
        except StaleStateError as e:
            raise HttpResponseError(str(e), status_code=502) from e
        return asdict(st) if st is not None and st.watermark else None

    def avg_len(self, index: SearchIndex, leg, cred=None) -> float:
        fields = leg.query.fields if getattr(leg, "query", None) is not None else None
        paths = tuple(f.path for f in fields) if fields else tuple(leg.fields if hasattr(leg, "fields") else leg)
        key = ("avg", index.table, paths)
        hit, ok = self._cache.get(key, self.stats_ttl) if cred is None else (None, False)
        if ok:
            return hit
        if fields:
            toks = fields[0].tokens_kql if len(fields) == 1 else "array_concat(" + ", ".join(f.tokens_kql for f in fields) + ")"
            csl = f"{q(index.table)} | sample 20000 | extend dl = array_length({toks}) | summarize avg_len = avg(dl)"
        else:
            csl = avg_len_query(index.table, list(paths))
        rows = self.conn.query(csl, credential=cred)[0]
        v = float((rows[0].get("avg_len") if rows else None) or 1.0)
        if cred is None:
            self._cache.put(key, v)
        return v

    def vocabulary(self, index: SearchIndex, cred=None, sample_rows: int = 20000) -> Dict[str, int]:
        """Term -> document frequency over a sample of the searchable text (speller, fuzzy)."""
        from .._query.text import KQL_WORD_REGEX
        cols = [p for p in index.searchable_fields() if "/" not in p and retrievable_leaf(index, p)]
        if not cols:
            return {}
        exprs = [f'extract_all(@"({KQL_WORD_REGEX})", tolower(tostring({q(c)})))' for c in cols]
        toks = exprs[0] if len(exprs) == 1 else "array_concat(" + ", ".join(exprs) + ")"
        csl = (f"{q(index.table)} | sample {int(sample_rows)} | project toks = set_union({toks}, dynamic([]))"
               f" | mv-expand tok = toks to typeof(string) | summarize df = count() by tok | where df >= 2"
               f" | top 200000 by df desc")
        rows = self.conn.query(csl, credential=cred)[0]
        return {r["tok"]: int(r["df"]) for r in rows if r.get("tok")}

    # ---------------------------------------------------------------- search
    def search(self, plan: Plan, cred=None, synonym_maps=None, *, _prepared_filters=None) -> RankedResult:
        from .._query.relevance import facet_rows_to_result
        dbg: Dict[str, Any] = {}
        t0 = _now()
        idx = plan.index
        plan.validate_recall()
        filters = _prepared_filters if _prepared_filters is not None else prepare_search_filters(plan, synonym_maps)
        texts = ([plan.text] if plan.text is not None else []) + list(plan.extra_text)
        approx_fields = sorted({l.field for l in plan.vectors if not l.exhaustive
                                and not (l.compression and l.compression.discard_originals)})
        names = {l.field: self.names(idx, l.field) for l in plan.vectors}
        for attempt in (0, 1):
            states = {f: self.state(idx, f, cred, refresh=attempt == 1) for f in approx_fields} if cred is None else {}
            # Ordered or trimmed keyword legs compute statistics in the ranking query.
            avg = self.avg_len(idx, texts[0], cred) if (texts and not plan.order_by and plan.security is None) else 0.0
            try:
                csl, params = build_search(plan, names, states, avg, _prepared_filters=filters)
            except IncompatibleGeneration as e:
                raise HttpResponseError(str(e), status_code=502) from e
            t = _now()
            try:
                tables = self.conn.query(csl, parameters=params, credential=cred)
                break
            except HttpResponseError as e:
                # a re-index swapped versions between our state read and the query: refresh once
                if attempt == 0 and any(
                    st is not None and any(missing_table(e, table) for table in (
                        names[f].index(st["index_version"]), names[f].centroids(st["index_version"])))
                    for f, st in states.items()
                ):
                    continue
                raise
        rows = tables[0] if tables else []
        meta = tables[len(plan.facets) + 1] if len(tables) > len(plan.facets) + 1 else []
        self._check_source_rows(meta)
        dbg["kusto_ms"] = _ms(t)
        dbg["index_versions"] = {f: (states.get(f) or {}).get("index_version") for f in names}
        hits, docs = [], {}
        total = meta[0].get("_total")
        if plan.include_total_count and (type(total) is not int or total < 0):
            raise HttpResponseError("Eventhouse returned an invalid search count", status_code=502)
        lo, hi = plan.fetch_from, plan.fetch_from + plan.fetch_count
        cols = list(dict.fromkeys([*plan.select, *plan.sort_select]))
        aliases = _doc_columns(cols, idx.key_field.name, reserved=_SEARCH_DOC_RESERVED)
        precise = {c for c in plan.sort_select if idx.field(c).type == "Edm.DateTimeOffset"}
        cipher = self.cipher(idx)
        for r in rows:
            hits.append({"id": r["id"], "score": float(r["score"]), "rank": int(r["rank"])})
            if lo < int(r["rank"]) <= hi and r.get("_present") is True:
                docs[r["id"]] = self._doc(idx, r, cols, cipher, aliases)
                for c in precise:
                    if docs[r["id"]][c] == "":
                        docs[r["id"]][c] = None
        self._check_ranked_hits(hits, plan.rank_pool if plan.client_order else plan.window)
        facets = None
        if plan.facets:
            facets = {}
            for i, spec in enumerate(plan.facets):
                ft = tables[1 + i] if len(tables) > 1 + i else []
                facets[spec.field] = facet_rows_to_result(spec, idx, ft)
        dbg["engine_ms"] = _ms(t0)
        if plan.debug:
            dbg["kql"] = csl
        return RankedResult(hits, docs, total, dbg, facets=facets,
                            order_applied=bool(plan.order_by and not plan.client_order))

    @staticmethod
    def _check_source_rows(meta):
        if len(meta) != 1 or type(meta[0].get("_ambiguous")) is not int or meta[0]["_ambiguous"] not in (0, 1):
            raise HttpResponseError("Eventhouse did not confirm current document revisions", status_code=502)
        if meta[0]["_ambiguous"]:
            raise HttpResponseError("Eventhouse source has ambiguous current document revisions", status_code=502)

    @staticmethod
    def _check_ranked_hits(hits, limit):
        ids = {h["id"] for h in hits}
        if (len(hits) > limit or len(ids) != len(hits)
                or any(not isinstance(i, str) or not i for i in ids)
                or any(h["rank"] != r for r, h in enumerate(hits, 1))):
            raise HttpResponseError("Eventhouse returned an invalid ranked window", status_code=502)

    @staticmethod
    def _doc(idx: SearchIndex, r: dict, cols: List[str], cipher=None, aliases=None) -> dict:
        key = idx.key_field.name
        d = {}
        for c in cols:
            v = r.get("id" if c == key else (aliases or {}).get(c, c))
            try:
                f = idx.field(c)
                if (f.type.startswith("Collection(") or f.fields) and isinstance(v, str) and v[:1] in "[{":
                    v = json.loads(v)
            except KeyError:
                pass
            d[c] = v
        if cipher is not None:
            d = cipher.decrypt_doc(d, key=r.get("id"))
        return d

    def fetch(self, index: SearchIndex, ids: Sequence[str], select: List[str], cred=None,
              security=None) -> Dict[str, dict]:
        """Documents by key. security: an _odata node (tier 4 trimming) applied server-side."""
        from .._query.odata import KqlContext
        out: Dict[str, dict] = {}
        ids = list(ids)
        cipher = self.cipher(index)
        pipe = None
        if security is not None:
            pipe = KqlContext(index).compile(security).pipe
        aliases = _doc_columns(select, index.key_field.name)
        for i in range(0, len(ids), 1000):
            csl = fetch_query(index.table, index.key_field.name, ids[i:i + 1000], select,
                              (f.name for f in index.fields), pipe)
            tables = self.conn.query(csl, credential=cred)
            self._check_source_rows(tables[1] if len(tables) > 1 else [])
            rows = tables[0] if tables else []
            for r in rows:
                if r["id"] in out:
                    raise HttpResponseError("Eventhouse returned duplicate document keys", status_code=502)
                out[r["id"]] = self._doc(index, r, select, cipher, aliases)
        return out

    def sample_rows(self, index: SearchIndex, match, filter_pipe: Optional[str], columns: List[str], top: int,
                    order_by: Optional[List[Tuple[str, bool]]] = None, cred=None) -> List[dict]:
        """Rows matching a text predicate (suggest / autocomplete)."""
        cols = [c for c in dict.fromkeys(columns) if c != index.key_field.name]
        csl = sample_query(index, match, filter_pipe, cols, top, order_by)
        tables = self.conn.query(csl, credential=cred)
        self._check_source_rows(tables[1] if len(tables) > 1 else [])
        cipher = self.cipher(index)
        return [dict(self._doc(index, r, cols, cipher), **{index.key_field.name: r["id"]}) for r in tables[0]]

    def document_count(self, index: SearchIndex, cred=None, security=None) -> int:
        from .._query.odata import KqlContext
        node = KqlContext(index).compile(security) if security is not None else None
        csl = count_query(index, node.pipe if node is not None else None)
        tables = self.conn.query(csl, credential=cred)
        self._check_source_rows(tables[1] if len(tables) > 1 else [])
        rows = tables[0]
        return int(rows[0]["Count"]) if rows else 0

    # ---------------------------------------------------------------- writes
    @staticmethod
    def check_write_actions(action_names, *, assume_new=False):
        if any(a in ("merge", "mergeOrUpload") or a == "upload" and not assume_new for a in action_names):
            raise PreviewFeatureNotAvailable(
                "direct Eventhouse document replacement", 2,
                "Merge, mergeOrUpload and replacement upload require atomic writes. "
                "Use fabric_assume_new=True only for append-only uploads of new, unique keys.")
        if any(a not in ("upload", "delete") for a in action_names):
            raise ValueError("unsupported indexing action")

    def index_actions(self, index: SearchIndex, actions: List[Tuple[str, dict]], cred=None,
                      assume_new: bool = False) -> List[IndexingResult]:
        if not actions:
            return []
        self.check_write_actions([a for a, _ in actions], assume_new=assume_new)
        key = index.key_field.name
        keys = [str(d[key]) for _, d in actions]
        if len(set(keys)) != len(keys):
            raise ValueError("a direct Eventhouse batch requires unique document keys")
        cipher = self.cipher(index)
        deletes = [str(d[key]) for a, d in actions if a == "delete"]
        uploads = [prepare_document(index, d, cipher=cipher) for a, d in actions if a == "upload"]
        for batch in _batches(uploads):
            self.conn.ingest_stream(index.table, batch, "FvsJsonMapping", credential=cred)
        if deletes:
            self._delete(index, deletes, cred)
        return [IndexingResult(key=k, succeeded=True, status_code=201 if a == "upload" else 200)
                for k, (a, _) in zip(keys, actions)]

    def _delete(self, index: SearchIndex, keys: List[str], cred=None):
        K = q(index.key_field.name)
        for i in range(0, len(keys), 1000):
            chunk = ", ".join(s(k) for k in keys[i:i + 1000])
            self.conn.mgmt(f".delete table {q(index.table)} records <| {q(index.table)} | where tostring({K}) in ({chunk})",
                           credential=cred)


def _all_fields(fields):
    for f in fields:
        yield f
        if f.fields:
            yield from _all_fields(f.fields)


# ============================================================================ Local (in-process)
class LocalEngine:
    """In-process engine: the preview MemoryBackend (e-means IVF in NumPy) for vectors, and a
    Python implementation of everything else (full filters, BM25 with analyzers and synonyms,
    compression, facets, security trimming). Tests, notebooks, and the reference server."""
    supports_window = True
    server_side_ai = False
    supports_ordered_window = True

    def __init__(self, index: SearchIndex, documents: Sequence[dict] = (), nlist: Optional[int] = None,
                 nprobe: int = 8, seed: int = 1234, synonym_maps: Sequence[Any] = (), labels: Sequence[Any] = (),
                 key_wrapper=None):
        index.permission_fields()
        self.index, self.nlist, self.nprobe, self.seed = index, nlist, nprobe, seed
        self._indexer_generation = uuid.uuid4().hex
        self._docs: Dict[str, dict] = {}
        self._rows_lock = threading.RLock()
        self._backends = {}
        self._toks: Dict[str, Dict[str, List[str]]] = {}
        self.counter = {"search": 0, "fetch": 0}
        self._synonyms = {getattr(m, "name", None): m for m in synonym_maps}
        self._labels = list(labels)
        self._cipher = None
        if index.encryption_key:
            from .._security.encryption import FieldCipher
            store: Dict[str, Any] = {}
            self._cipher = FieldCipher(index, key_wrapper, lambda: store.get("w"), lambda w: store.__setitem__("w", w))
        if documents:
            self.index_actions(index, [("upload", d) for d in documents])

    @property
    def docs(self) -> Dict[str, dict]:
        """Detached diagnostic copy of stored rows; use indexing methods to write."""
        with self._rows_lock:
            rows = self._docs.copy()
        return deepcopy(rows)

    def get_index(self, name: str, cred=None) -> SearchIndex:
        if name != self.index.name:
            raise ResourceNotFoundError(f"index {name!r} not found", status_code=404)
        self.index.permission_fields()
        return self.index

    def synonym_maps(self, index, cred=None):
        from .._query.analysis import Synonyms
        return {n: Synonyms.parse(m.synonyms) for n, m in self._synonyms.items()}

    def labels(self, cred=None):
        return list(self._labels)

    def cipher(self, index):
        return self._cipher

    def vocabulary(self, index, cred=None) -> Dict[str, int]:
        """Surface words (lower-cased, not stemmed) with their document frequency (speller)."""
        from .._query.analysis import build_analyzer
        an = build_analyzer(None)
        paths = [p for p in index.searchable_fields() if retrievable_leaf(index, p)]
        df: Dict[str, int] = {}
        with self._rows_lock:
            rows = list(self._docs.values())
        for d in rows:
            seen = set()
            for p in paths:
                for v in _values(self._plain(d), p):
                    seen.update(an.terms(v))
            for t in seen:
                df[t] = df.get(t, 0) + 1
        return df

    def _ensure(self, field, metric, dims):
        if field in self._backends:
            return self._backends[field]
        import numpy as np
        import pandas as pd
        from .._notebook.backends.memory import MemoryBackend
        key = self.index.key_field.name
        rows = [(d[key], d[field]) for d in self._docs.values() if d.get(field) is not None]
        be = None
        if rows:
            ids, vectors = zip(*rows)
            be = MemoryBackend(ids, np.asarray(vectors).reshape(-1, dims), pd.DataFrame({"id": ids}),
                               nprobe=self.nprobe, metric=metric, nlist=self.nlist, seed=self.seed)
        self._backends[field] = be
        return be

    def _plain(self, d: dict) -> dict:
        return self._cipher.decrypt_doc(d) if self._cipher is not None else d

    def _field_tokens(self, k: str) -> Dict[str, List[str]]:
        t = self._toks.get(k)
        if t is None:
            from .._query.lucene import text_fields
            tf = text_fields(self.index, self.index.searchable_fields())
            d = self._docs[k]
            t = {f.path: [x for v in _values(d, f.path) for x in f.index_analyzer.terms(v)] for f in tf}
            self._toks[k] = t
        return t

    def _allowed(self, node, synonym_maps) -> Optional[set]:
        from .._query.odata import matches
        if node is None:
            return None
        tm = _text_match(self.index, synonym_maps)
        return {k for k, d in self._docs.items() if matches(node, d, tm)}

    def _bm25(self, leg, allowed: Optional[set], k1: float = 1.2, b: float = 0.75,
              visible: Optional[set] = None) -> List[Tuple[str, float]]:
        """visible: the security-trimmed key set. N, document frequencies and the average length are
        counted over it, so scores do not reveal how many hidden documents contain a term."""
        tq = leg.query
        paths = [f.path for f in tq.fields]
        keys = list(self._docs) if allowed is None else [k for k in self._docs if k in allowed]
        matched = [k for k in keys if tq.matches(self._docs[k], self._field_tokens(k))]
        stat_keys = list(self._docs) if visible is None else [k for k in self._docs if k in visible]
        n_all = max(1, len(stat_keys))
        lens = [sum(len(self._field_tokens(k)[p]) for p in paths) for k in stat_keys]
        avg = (sum(lens) / len(lens)) if lens else 1.0
        df = {}
        for t in tq.scoring:
            df[t] = sum(1 for k in stat_keys if any(t in self._field_tokens(k)[p] for p in paths))
        idf = {t: math.log(1.0 + (n_all - c + 0.5) / (c + 0.5)) for t, c in df.items() if c > 0}
        groups: Dict[float, List[str]] = {}
        for p in paths:
            groups.setdefault(float((leg.field_weights or {}).get(p, 1.0)), []).append(p)
        out = []
        for k in matched:
            ft = self._field_tokens(k)
            score = 0.0
            for w, ps in groups.items():
                toks = [x for p in ps for x in ft[p]]
                dl = len(toks)
                counts: Dict[str, int] = {}
                for x in toks:
                    if x in tq.scoring or any(x.startswith(p) for p in tq.prefixes):
                        counts[x] = counts.get(x, 0) + 1
                for x, tf in counts.items():
                    score += w * float(tq.scoring.get(x, 1.0)) * idf.get(x, 1.0) * tf * (k1 + 1) / (
                        tf + k1 * (1 - b + b * dl / max(avg, 1e-9)))
            out.append((k, score))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out[:leg.k], matched

    def _vector(self, plan: Plan, leg, allowed: Optional[set]):
        import numpy as np
        import pandas as pd
        from .._notebook.filters import In
        def frame(pairs, k):
            pairs = sorted(pairs, key=lambda x: (-x[0], x[1]))[:k]
            return pd.DataFrame({"id": [i for _, i in pairs], "score": [s for s, _ in pairs]})

        mode = "preFilter" if plan.security is not None else plan.filter_mode
        candidate_filter = allowed if mode == "preFilter" or leg.exhaustive else None
        kk = leg.candidate_limit(mode, allowed is not None)
        if leg.compression is not None and not leg.exhaustive:
            from .._query.quantization import code_column, encode, scale_column, score_codes
            spec = leg.compression
            codes, scale = encode(leg.vector, spec, leg.metric)
            dims = spec.truncate or leg.dims
            cand = []
            for k, d in self._docs.items():
                if candidate_filter is not None and k not in candidate_filter:
                    continue
                c = d.get(code_column(leg.field))
                if c is None:
                    continue
                cand.append((score_codes(codes, scale, c, d.get(scale_column(leg.field)), spec, leg.metric, dims), k))
            cand.sort(key=lambda x: (-x[0], x[1]))
            cand = cand[:kk]
            if spec.rescore:
                cand = self._exact_vectors(leg, {i for _, i in cand})
            res = frame(cand, leg.k)
        elif leg.exhaustive or leg.metric == "dotProduct":
            res = frame(self._exact_vectors(leg, candidate_filter), kk)
        else:
            be = self._ensure(leg.field, leg.metric, leg.dims)
            if be is None:
                return frame([], 0)
            q_ = np.asarray(leg.vector, dtype="float64")
            nprobe = leg.nprobe or max(1, round(be.nprobe * {"fast": .5, "balanced": 1, "accurate": 2}.get(leg.effort or "balanced", 1)))
            flt = In("id", tuple(sorted(candidate_filter))) if candidate_filter is not None else None
            exact = flt is not None and (len(candidate_filter) <= 20000 or len(candidate_filter) / be.total_rows() < 0.01)
            res, _ = be.vector_search(q_, kk, nprobe, flt, exact)
        if allowed is not None:
            res = res[res["id"].astype(str).isin(allowed)]
        for threshold in (leg.min_similarity, leg.min_search_score):
            if threshold is not None:
                res = res[res["score"] >= threshold]
        return res.head(leg.k).reset_index(drop=True)

    def _exact_vectors(self, leg, allowed):
        import numpy as np
        from .._query.ai import l2_normalize
        qv = np.asarray(l2_normalize(leg.vector) if leg.metric == "cosine" else leg.vector, dtype="float64")
        result = []
        for k, d in self._docs.items():
            if (allowed is not None and k not in allowed) or d.get(leg.field) is None:
                continue
            dv = np.asarray(d[leg.field], dtype="float64")
            if leg.metric == "euclidean":
                diff = qv - dv
                score = -float(diff @ diff)
            else:
                score = float(qv @ dv)
            result.append((score, k))
        return result

    def search(self, plan: Plan, cred=None, synonym_maps=None) -> RankedResult:
        t0 = _now()
        plan.validate_recall()
        with self._rows_lock:
            hits, rows, total, facets = self._search_snapshot(plan, synonym_maps)
            page = [h["id"] for h in hits[plan.fetch_from:plan.fetch_from + plan.fetch_count]]
            select, cipher = tuple(dict.fromkeys([*plan.select, *plan.sort_select])), self._cipher

        def snapshot_fetch(ids, fields):
            return self._project_rows(rows, ids, fields, cipher)

        docs = snapshot_fetch(page, select)
        return RankedResult(hits, docs, total, {"engine_ms": _ms(t0)}, facets=facets,
                            snapshot_fetch=snapshot_fetch, order_applied=bool(plan.order_by and not plan.client_order))

    def _search_snapshot(self, plan: Plan, synonym_maps):
        import pandas as pd
        from .._notebook.fusion import rrf
        from .._query.relevance import compute_facets
        self.counter["search"] += 1
        allowed_main = self._allowed(plan.effective_filter(), synonym_maps)
        lists, weights, names = [], [], []
        for leg in plan.vectors:
            allowed = self._allowed(plan.effective_filter(leg), synonym_maps) if leg.own_filter else allowed_main
            lists.append(self._vector(plan, leg, allowed)); weights.append(leg.weight); names.append(leg.name)
        matched_main, matched_text = [], {}
        texts = ([plan.text] if plan.text is not None else []) + list(plan.extra_text)
        visible = self._allowed(plan.security, synonym_maps) if (texts and plan.security is not None) else None
        for t in texts:
            top, matched = self._bm25(t, allowed_main, visible=visible)
            if not plan.vectors and (plan.include_total_count or plan.facets):
                matched_text.update(dict.fromkeys(matched))
            if t is plan.text:
                matched_main = matched
            lists.append(pd.DataFrame({"id": [k for k, _ in top], "score": [s for _, s in top]}))
            weights.append(t.weight); names.append(t.name)
        if plan.browse:
            ids = [i for i in self._docs if allowed_main is None or i in allowed_main]
            hits = [{"id": i, "score": 1.0} for i in ids]
        elif len(lists) == 1:
            hits = [{"id": str(i), "score": float(sc)} for i, sc in zip(lists[0]["id"], lists[0]["score"])]
        else:
            fused = rrf(lists, weights, names, plan.rrf_k)
            hits = [{"id": str(i), "score": float(sc)} for i, sc in zip(fused["id"], fused["score"])]
        hits = sorted(hits, key=lambda h: (-h["score"], h["id"]))
        if not plan.browse:
            hits = hits[:plan.rank_pool or plan.window]
        population = [h["id"] for h in hits]
        if plan.order_by and not plan.client_order:
            order_hits(hits, plan, self._docs)
        if not plan.client_order:
            hits = hits[:plan.window]
        for r, h in enumerate(hits, 1):
            h["rank"] = r
        # Published rows are owned by the engine and replaced, never edited in place.
        ranked_rows = {h["id"]: self._docs[h["id"]] for h in hits}
        total = None
        text_only = bool(texts and not plan.vectors)
        if plan.include_total_count:
            total = len(matched_text if text_only else population)
        facets = None
        if plan.facets:
            if text_only:
                src = matched_text
            else:
                src = population
                if not plan.browse and plan.facet_mode == "countAllResults":
                    src = list(dict.fromkeys(src + matched_main))
            facets = compute_facets(plan.facets, plan.index, [self._docs[k] for k in src])
        return hits, ranked_rows, total, facets

    @staticmethod
    def _project_rows(rows, ids, select, cipher):
        out = {}
        for i in ids:
            row = rows.get(i)
            if row is not None:
                d = deepcopy({c: row.get(c) for c in select})
                out[i] = cipher.decrypt_doc(d, key=i) if cipher is not None else d
        return out

    def fetch(self, index, ids, select, cred=None, security=None):
        from .._query.odata import matches
        with self._rows_lock:
            self.counter["fetch"] += 1
            rows = {i: row for i in ids if (row := self._docs.get(i)) is not None
                    and (security is None or matches(security, row))}
            select, cipher = tuple(select), self._cipher
        return self._project_rows(rows, rows.keys(), select, cipher)

    def sample_rows(self, index, predicate, filter_pipe, columns, top, order_by=None, cred=None):
        """predicate / filter_pipe are callables here: doc -> bool."""
        key = index.key_field.name
        with self._rows_lock:
            rows = list(self._docs.values())
        rows = [d for d in rows if (filter_pipe is None or filter_pipe(d)) and predicate(d)]
        for c, desc in reversed(order_by or []):
            rows.sort(key=lambda d: (d.get(c) is None, d.get(c)), reverse=desc)
        selected = list(dict.fromkeys(columns + [key]))
        out = [deepcopy({c: d.get(c) for c in selected}) for d in rows[:top]]
        return [self._cipher.decrypt_doc(d) for d in out] if self._cipher is not None else out

    def document_count(self, index, cred=None, security=None) -> int:
        from .._query.odata import matches
        with self._rows_lock:
            if security is None:
                return len(self._docs)
            rows = list(self._docs.values())
        return sum(matches(security, row) for row in rows)

    def index_actions(self, index, actions, cred=None, assume_new=False):
        with self._rows_lock:
            return self._index_actions(index, actions)

    def _index_actions(self, index, actions):
        key = index.key_field.name
        out = []
        self._backends.clear()   # even a partially applied batch invalidates the vector view
        for a, d in actions:
            k = str(d[key])
            if a == "delete":
                self._docs.pop(k, None)
                out.append(IndexingResult(key=k, succeeded=True, status_code=200))
            elif a == "merge" and k not in self._docs:
                out.append(IndexingResult(key=k, succeeded=False, status_code=404, error_message="Document not found."))
            else:
                base = dict(self._plain(self._docs.get(k, {}))) if a in ("merge", "mergeOrUpload") else {}
                base = {c: v for c, v in base.items() if not c.startswith("fvs_")}
                base.update({c: v for c, v in d.items() if not c.startswith("@search.")})
                self._docs[k] = prepare_document(index, deepcopy(base), cipher=self._cipher)
                out.append(IndexingResult(key=k, succeeded=True, status_code=201 if a == "upload" else 200))
            self._toks.pop(k, None)
        return out


def _values(doc, path):
    from .._query.analysis import values_at
    return values_at(doc, path)


# ============================================================================ HTTP endpoint (AI Search REST shape)
class EndpointEngine:
    supports_window = False      # each page is a fresh request
    server_side_ai = True        # text vector queries and semantic ranking run on the server

    def __init__(self, endpoint: str, pipeline, credential, audience: Optional[str], api_version: str):
        from ..identity import auth_headers
        self.base = endpoint.rstrip("/")
        self.http, self.cred, self.api_version = pipeline, credential, api_version
        self.scope = audience
        self._auth = auth_headers

    def _h(self, cred=None, query_source_authorization=None):
        h = self._auth(cred or self.cred, self.scope) if (cred or self.cred) is not None else {}
        if query_source_authorization:
            h["x-ms-query-source-authorization"] = query_source_authorization
        return h

    def _url(self, path: str) -> str:
        return f"{self.base}{path}{'&' if '?' in path else '?'}api-version={self.api_version}"

    def get_index(self, name, cred=None):
        return None   # definition stays on the server

    def search_raw(self, index_name: str, body: dict, cred=None, query_source_authorization: Optional[str] = None) -> dict:
        h = self._h(cred, query_source_authorization)
        return self.http.send("POST", self._url(f"/indexes/{index_name}/docs/search"), h, json_body=body).json()

    def search_next(self, index_name, link, body, query_source_authorization=None, *, validate_continuation=None):
        from urllib.parse import quote, unquote, urljoin, urlsplit
        url = self._url(f"/indexes/{index_name}/docs/search")
        if link:
            dest = urlsplit(urljoin(url, link))
            origin = urlsplit(url)
            paths = {origin.path, origin.path.removesuffix("/search")}
            paths.add(f"{origin.path.rsplit('/indexes/', 1)[0]}/indexes('{quote(index_name, safe='')}')/docs/search.post.search")
            paths.add(f"{origin.path.rsplit('/indexes/', 1)[0]}/indexes('{quote(index_name, safe='')}')/docs")
            if ((dest.scheme, dest.netloc) != (origin.scheme, origin.netloc) or dest.fragment
                    or unquote(dest.path) not in {unquote(p) for p in paths}):
                raise ValueError("search continuation must stay on the configured index search endpoint")
            url = dest.geturl()
        if validate_continuation is not None:
            validate_continuation(url if link else None)
        return self.http.send("POST" if body is not None else "GET", url,
                              self._h(query_source_authorization=query_source_authorization), json_body=body).json()

    def get_document(self, index_name: str, key: str, select: Optional[List[str]], cred=None,
                     query_source_authorization=None) -> dict:
        from urllib.parse import quote
        sel = f"?$select={','.join(select)}" if select else ""
        return self.http.send("GET", self._url(f"/indexes/{index_name}/docs/{quote(str(key), safe='')}{sel}"),
                              self._h(cred, query_source_authorization)).json()

    def document_count(self, index_name: str, cred=None, query_source_authorization=None) -> int:
        return int(self.http.send("GET", self._url(f"/indexes/{index_name}/docs/$count"),
                                  self._h(cred, query_source_authorization)).text().strip().lstrip("\ufeff"))

    def post_raw(self, index_name: str, op: str, body: dict, cred=None, query_source_authorization=None) -> dict:
        """docs/suggest and docs/autocomplete."""
        return self.http.send("POST", self._url(f"/indexes/{index_name}/docs/{op}"),
                              self._h(cred, query_source_authorization), json_body=body).json()

    def index_raw(self, index_name: str, actions: List[dict], cred=None) -> List[IndexingResult]:
        r = self.http.send("POST", self._url(f"/indexes/{index_name}/docs/index"), self._h(cred),
                           json_body={"value": actions}, retryable=False).json()
        return [IndexingResult(key=v["key"], succeeded=v["status"], status_code=v.get("statusCode", 200),
                               error_message=v.get("errorMessage")) for v in r.get("value", [])]
