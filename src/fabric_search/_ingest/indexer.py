"""SDK indexer pipeline (tier 2): data source -> field mappings -> skillset -> index projections
-> upload, with high-water-mark change detection and soft-delete detection.

    reader   OneLake Files / ADLS Gen2 / Blob (REST + Entra ID), Lakehouse Delta tables (deltalake),
             Eventhouse tables (KQL), inline records
    extract  txt md csv json xml html htm docx pptx (pdf with pypdf); parsing modes default,
             json, jsonArray, jsonLines, delimitedText
    skills   SplitSkill, AzureOpenAIEmbeddingSkill, WebApiSkill, ShaperSkill, MergeSkill, ConditionalSkill
    project  index projections (one parent -> many chunk documents) with stale-chunk cleanup

Run it from a scheduled Fabric notebook or any job; it is incremental, so re-running only picks
up changed rows / files. State (tracking value, execution history) lives in the registry.
Failed or unconfirmed writes keep the previous checkpoint; the next run replays that range.
"""
from __future__ import annotations

import base64
import csv
import email.utils
import io
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from copy import deepcopy
from datetime import datetime, timezone
from numbers import Real
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import quote

from .._destinations import ONELAKE, STORAGE_SCOPE, custom_headers, skill_destinations, skill_target, storage_origin
from ..exceptions import HttpResponseError

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".xml", ".log", ".yaml", ".yml", ".tsv", ".jsonl"}
_MISSING = object()


# =========================================================================== extraction
def _strip_html(s: str) -> str:
    import html
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?s)<br\s*/?>|</p>|</div>|</h\d>|</li>", "\n", s)
    return re.sub(r"[ \t]+", " ", html.unescape(re.sub(r"(?s)<[^>]+>", " ", s))).strip()


def _office_text(data: bytes, ext: str) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = ["word/document.xml"] if ext == ".docx" else sorted(
            (n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)),
            key=lambda n: int(re.findall(r"\d+", n)[-1]))
        out = []
        for n in names:
            root = ET.fromstring(z.read(n))
            paras = []
            for p in root.iter():
                if p.tag.endswith("}p"):
                    t = "".join(x.text or "" for x in p.iter() if x.tag.endswith("}t"))
                    if t.strip():
                        paras.append(t)
            out.append("\n".join(paras))
        return "\n\n".join(out)


def extract_text(name: str, data: bytes, warnings: List[str]) -> Optional[str]:
    ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
    if ext in TEXT_EXT:
        return data.decode("utf-8")
    if ext in (".html", ".htm"):
        return _strip_html(data.decode("utf-8"))
    if ext in (".docx", ".pptx"):
        return _office_text(data, ext)
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ValueError("PDF text extraction requires the pypdf package") from e
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    warnings.append(f"{name}: unsupported file type {ext or '(none)'}; skipped")
    return None


def parse_records(name: str, text: str, mode: str, delimiter: str = ",") -> List[dict]:
    if mode == "json":
        return [json.loads(text)]
    if mode == "jsonArray":
        v = json.loads(text)
        if not isinstance(v, list):
            raise ValueError("jsonArray parsing requires an array")
        return v
    if mode == "jsonLines":
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    if mode == "delimitedText":
        return list(csv.DictReader(io.StringIO(text), delimiter=delimiter, strict=True))
    raise ValueError(f"unknown parsing mode {mode}")


# =========================================================================== readers
def _parse_conn(cs: str) -> Dict[str, str]:
    out = {}
    for part in (cs or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().lower()] = v.strip()
        elif part.strip():
            out["uri"] = part.strip()
    return out


def _rfc1123(s: str) -> datetime:
    return email.utils.parsedate_to_datetime(s).astimezone(timezone.utc)


class Reader:
    """yields (record, deleted) and exposes .tracking after the iteration."""

    def __init__(self, ds, http, cred, *, kusto_factory=None, delta_reader=None, parsing_mode: str = "default",
                 delimiter: str = ",", warnings: Optional[List[str]] = None, track_file_mtime=False, row_key=None):
        self.ds, self.http, self.cred = ds, http, cred
        self.kusto_factory = kusto_factory
        self.delta_reader = delta_reader
        self.mode, self.delim = parsing_mode or "default", delimiter
        self.warnings = warnings if warnings is not None else []
        self.tracking = None
        self.track_file_mtime = track_file_mtime
        self.row_key = row_key

    # ---------------------------------------------------------------- helpers
    def _h(self):
        from ..identity import auth_headers
        if not callable(getattr(self.cred, "token", None)):
            raise ValueError("OneLake and Azure Storage indexers require a token credential")
        h = auth_headers(self.cred, STORAGE_SCOPE)
        h["x-ms-version"] = "2023-11-03"
        return h

    def _hwm_col(self):
        p = self.ds.data_change_detection_policy
        return getattr(p, "high_water_mark_column_name", None)

    def _is_deleted(self, rec: dict) -> bool:
        p = self.ds.data_deletion_detection_policy
        if p is None:
            return False
        return str(rec.get(p.soft_delete_column_name)) == str(p.soft_delete_marker_value)

    # ---------------------------------------------------------------- dispatch
    def read(self, tracking) -> Iterator[Tuple[dict, bool]]:
        t = self.ds.type
        if t == "fabricInline":
            yield from self._rows(self.ds.fabric_records or [], tracking)
        elif t == "fabricEventhouseTable":
            yield from self._eventhouse(tracking)
        elif t == "fabricLakehouseTable":
            yield from self._delta(tracking)
        elif t in ("onelake", "adlsgen2", "azureblob"):
            yield from self._files(tracking)
        else:
            raise ValueError(f"unknown data source type {t!r}")

    def _rows(self, rows, tracking):
        col = self._hwm_col()
        if not col and self.ds.type != "fabricLakehouseTable":
            for r in rows:
                r = dict(r)
                yield r, self._is_deleted(r)
            return
        tracking = _tracking_value(tracking) if col and tracking is not None else None
        best = tracking
        revisions = []
        seen = {}
        for r in rows:
            r = dict(r)
            v = None
            if col:
                v = r.get(col)
                if self.ds.type == "fabricLakehouseTable" and (v is None or isinstance(v, str) and not v.strip()):
                    raise ValueError("tracked Delta row is missing a high-water mark")
                if v is not None:
                    v = _tracking_value(v)
                if v is not None and best is not None and type(v) is not type(best) and not (
                        isinstance(v, (int, float)) and isinstance(best, (int, float))):
                    raise ValueError("high-water marks must use one comparable type")
                if tracking is not None and v is not None and v <= tracking:
                    continue
                if v is not None and (best is None or v > best):
                    best = v
            if self.row_key is not None:
                key = self.row_key(r)
                if key is not None:
                    marks = seen.setdefault(key, set())
                    if v in marks or (marks and (v is None or None in marks)):
                        raise ValueError("source revisions for the same mapped key have ambiguous high-water marks")
                    marks.add(v)
            revisions.append((v, r))
        if col:
            revisions.sort(key=lambda item: (item[0] is not None, item[0]))
        for _, r in revisions:
            yield r, self._is_deleted(r)
        self.tracking = best if col else None

    def _eventhouse(self, tracking):
        from .._engines.kql import q
        from .where import check_where
        pred = check_where(self.ds.container.query)
        c = _parse_conn(self.ds.connection_string)
        conn = self.kusto_factory(c.get("uri"), c.get("database"))
        T = q(self.ds.container.name)
        col = self._hwm_col()
        if pred:
            schema = conn.query(f"{T} | getschema | project ColumnName")[0]
            if not schema:
                raise ValueError("source.where requires the source table schema")
            check_where(pred, columns={r["ColumnName"] for r in schema})
        w = f" | where {pred}" if pred else ""
        csl = f"{T}{w}" + (f" | order by {q(col)} asc" if col else "")
        yield from self._rows(conn.query(csl, options={"notruncation": True})[0], tracking)

    def _delta(self, tracking):
        if self.delta_reader is None:
            raise ValueError("fabricLakehouseTable needs an operator-supplied fabric_delta_reader= or an Eventhouse shortcut")
        c = _parse_conn(self.ds.connection_string)
        rows = self.delta_reader(c["workspace"], c["item"], self.ds.container.name)
        yield from self._rows(rows, tracking)

    # ---------------------------------------------------------------- files
    def _list(self) -> Iterator[dict]:
        t, c = self.ds.type, _parse_conn(self.ds.connection_string)
        folder = (self.ds.container.name or "").strip("/")
        prefix = (self.ds.container.query or "").strip("/")
        host = storage_origin(ONELAKE if t == "onelake" else c["uri"], t)
        if t == "azureblob":
            base = host
            cont, pre = folder.split("/", 1) if "/" in folder else (folder, "")
            pre = "/".join(x for x in (pre, prefix) if x)
            marker = ""
            while True:
                url = f"{base}/{quote(cont)}?restype=container&comp=list&prefix={quote(pre)}" + \
                      (f"&marker={quote(marker)}" if marker else "")
                root = ET.fromstring(self.http.send("GET", url, self._h()).body)
                for b in root.iter("Blob"):
                    props = b.find("Properties")
                    yield {"name": b.findtext("Name"), "url": f"{base}/{quote(cont)}/{quote(b.findtext('Name'))}",
                           "last_modified": _rfc1123(props.findtext("Last-Modified")),
                           "size": int(props.findtext("Content-Length") or 0),
                           "content_type": props.findtext("Content-Type")}
                marker = root.findtext("NextMarker") or ""
                if not marker:
                    return
        if t == "onelake":
            fs, base_dir = c["workspace"], f"{c['item']}/Files/{folder}".rstrip("/")
        else:
            fs, _, base_dir = folder.partition("/")
        directory = "/".join(x for x in (base_dir, prefix) if x)
        cont = ""
        while True:
            url = f"{host}/{quote(fs)}?resource=filesystem&recursive=true&directory={quote(directory)}" + \
                  (f"&continuation={quote(cont)}" if cont else "")
            r = self.http.send("GET", url, self._h())
            for p in (r.json() or {}).get("paths", []):
                if str(p.get("isDirectory", "false")).lower() == "true":
                    continue
                yield {"name": p["name"], "url": f"{host}/{quote(fs)}/{quote(p['name'])}",
                       "last_modified": _rfc1123(p["lastModified"]), "size": int(p.get("contentLength") or 0),
                       "content_type": None}
            cont = r.headers.get("x-ms-continuation", "")
            if not cont:
                return

    def _files(self, tracking):
        since = datetime.fromisoformat(tracking) if tracking and self.track_file_mtime else None
        best = since
        for f in self._list():
            lm = f["last_modified"]
            if since is not None and lm <= since:
                continue
            if best is None or lm > best:
                best = lm
            data = self.http.send("GET", f["url"], self._h()).body
            meta = {"metadata_storage_path": f["url"], "metadata_storage_name": f["name"].rsplit("/", 1)[-1],
                    "metadata_storage_last_modified": lm.isoformat().replace("+00:00", "Z"),
                    "metadata_storage_size": f["size"], "metadata_content_type": f["content_type"]}
            text = extract_text(f["name"], data, self.warnings)
            if text is None:
                continue
            if self.mode == "default":
                yield dict(meta, content=text), False
            else:
                for i, rec in enumerate(parse_records(f["name"], text, self.mode, self.delim)):
                    if not isinstance(rec, dict):
                        raise ValueError("structured source records must be objects")
                    rec = dict(meta, **rec)
                    rec.setdefault("AzureSearch_DocumentKey", f"{f['url']}#{i}")
                    yield rec, self._is_deleted(rec)
        if self.track_file_mtime:
            self.tracking = best.isoformat() if best else tracking


def _tracking_value(v):
    if isinstance(v, datetime):
        return (v.astimezone(timezone.utc) if v.tzinfo else v.replace(tzinfo=timezone.utc)).isoformat(
            timespec="microseconds").replace("+00:00", "Z")
    if type(v) in (int, str) or type(v) is float and math.isfinite(v):
        return v
    raise ValueError("unsupported high-water mark value")


# =========================================================================== field mappings
def apply_mapping_function(fn, v):
    if fn is None or v is None:
        return v
    name, p = fn.name, fn.parameters or {}
    if name == "base64Encode":
        s = base64.urlsafe_b64encode(str(v).encode()).decode()
        return s.rstrip("=") if p.get("useHttpServerUtilityUrlTokenEncode", True) else s
    if name == "base64Decode":
        s = str(v)
        return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4)).decode()
    if name == "urlEncode":
        return quote(str(v), safe="")
    if name == "urlDecode":
        from urllib.parse import unquote
        return unquote(str(v))
    if name == "extractTokenAtPosition":
        parts = str(v).split(p.get("delimiter", " "))
        i = int(p.get("position", 0))
        return parts[i] if -len(parts) <= i < len(parts) else None
    if name == "jsonArrayToStringCollection":
        return [str(x) for x in json.loads(v)] if isinstance(v, str) else list(v)
    raise ValueError(f"unknown field mapping function {name}")


def apply_field_mappings(rec: dict, mappings, index) -> dict:
    names = {f.name for f in index.fields}
    out = {k: v for k, v in rec.items() if k in names}
    for m in mappings or []:
        out[m.target_field_name] = apply_mapping_function(m.mapping_function, rec.get(m.source_field_name))
    key = index.key_field.name
    if out.get(key) in (None, ""):
        src = rec.get("AzureSearch_DocumentKey") or rec.get("metadata_storage_path")
        if src is not None:
            out[key] = base64.urlsafe_b64encode(str(src).encode()).decode().rstrip("=")
    return out


# =========================================================================== enrichment tree
_VALUE = ()  # Not a string key, so a literal object cannot collide with scalar metadata.


def _wrap(v):
    if isinstance(v, list):
        return [_wrap(x) for x in v]
    if isinstance(v, dict):
        return {k: _wrap(x) for k, x in v.items()}
    return {_VALUE: v}


def _unwrap(n):
    if isinstance(n, list):
        return [_unwrap(x) for x in n]
    if not isinstance(n, dict):
        return n
    kids = {k: _unwrap(v) for k, v in n.items() if k != _VALUE}
    return kids if _VALUE not in n or (kids and n[_VALUE] is None) else n[_VALUE]


def _parts(path: str) -> List[str]:
    if not path.startswith("/document"):
        raise ValueError(f"paths start with /document: {path}")
    return [p for p in path[len("/document"):].split("/") if p]


def _instances(root, parts, *, require_path=False) -> List[Tuple[dict, List[str]]]:
    """(node, concrete path) for a context path with * wildcards."""
    out = [(root, [])]
    for p in parts:
        nxt = []
        for node, cp in out:
            if p == "*":
                if isinstance(node, list):
                    nxt += [(x, cp + [str(i)]) for i, x in enumerate(node)]
                elif require_path:
                    raise ValueError("projection source must contain a collection at its wildcard path")
            else:
                child = node.get(p) if isinstance(node, dict) else None
                if child is not None:
                    nxt.append((child, cp + [p]))
                elif require_path:
                    raise ValueError("projection source path is missing")
        out = nxt
    return out


def _get(root, inst, ctx_parts, src: str, *, default=None):
    sp = _parts(src)
    if sp[:len(ctx_parts)] == ctx_parts:
        node, rest = inst, sp[len(ctx_parts):]
    else:
        node, rest = root, sp
    vals = [node]
    multi = False
    for p in rest:
        nxt = []
        for n in vals:
            if p == "*":
                multi = True
                if isinstance(n, list):
                    nxt += n
                elif default is _MISSING:
                    return default
            elif isinstance(n, dict) and p in n:
                nxt.append(n[p])
            elif default is _MISSING:
                return default
        vals = nxt
    if not vals:
        return default
    return [_unwrap(v) for v in vals] if multi else _unwrap(vals[0])


# =========================================================================== skills
def split_text(text: str, mode: str, max_len: int, overlap: int, max_pages: int, unit: str) -> List[str]:
    if not text:
        return []
    f = 4 if unit == "azureOpenAITokens" else 1
    max_len, overlap = max_len * f, overlap * f
    sents = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", text) if s.strip()]
    if mode == "sentences":
        return sents[:max_pages] if max_pages else sents
    pages, cur = [], ""
    for s in sents:
        while len(s) > max_len:                         # hard-split very long sentences
            if cur:
                pages.append(cur); cur = ""
            pages.append(s[:max_len]); s = s[max_len:]
        if cur and len(cur) + 1 + len(s) > max_len:
            pages.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail + " " + s).strip() if tail else s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        pages.append(cur)
    return pages[:max_pages] if max_pages else pages


_COND = re.compile(r"\$\(([^)]+)\)|'([^']*)'|(==|!=|&&|\|\||!|\(|\))|(null|true|false)|(-?\d+(?:\.\d+)?)|\s+")


def eval_condition(expr: str, lookup: Callable[[str], Any]) -> bool:
    """ConditionalSkill expressions: = $(/document/x) == 'a' && !$(/document/y) ..."""
    s = expr.strip()
    if s.startswith("="):
        s = s[1:]
    toks, pos = [], 0
    while pos < len(s):
        m = _COND.match(s, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot parse condition near {s[pos:pos + 15]!r}")
        pos = m.end()
        if m.group(1):
            toks.append(("v", lookup(m.group(1))))
        elif m.group(2) is not None:
            toks.append(("v", m.group(2)))
        elif m.group(3):
            toks.append(("op", m.group(3)))
        elif m.group(4):
            toks.append(("v", {"null": None, "true": True, "false": False}[m.group(4)]))
        elif m.group(5):
            toks.append(("v", float(m.group(5))))
    i = 0

    def peek():
        return toks[i] if i < len(toks) else ("eof", None)

    def take():
        nonlocal i
        i += 1
        return toks[i - 1]

    def or_():
        v = and_()
        while peek() == ("op", "||"):
            take(); r = and_(); v = bool(v) or bool(r)
        return v

    def and_():
        v = cmp_()
        while peek() == ("op", "&&"):
            take(); r = cmp_(); v = bool(v) and bool(r)
        return v

    def cmp_():
        a = un()
        if peek() in (("op", "=="), ("op", "!=")):
            op = take()[1]
            b = un()
            return (a == b) if op == "==" else (a != b)
        return a

    def un():
        k, v = peek()
        if (k, v) == ("op", "!"):
            take()
            return not bool(un())
        if (k, v) == ("op", "("):
            take(); r = or_(); take()
            return r
        take()
        return v
    return bool(or_())


class SkillRunner:
    """Runs a skillset. run_many() runs each skill once over the documents of a whole batch of rows, so
    embedding calls and cache lookups are batched across rows, not made per row."""

    def __init__(self, http, cred, embedder: Optional[Callable[[List[str], Any], List[List[float]]]] = None,
                 cache=None, allowed_skill_destinations=None):
        self.http, self.cred, self.embedder, self.cache = http, cred, embedder, cache
        self.allowed_skill_destinations = skill_destinations(allowed_skill_destinations)
        self.embeddings_created = self.embeddings_reused = 0

    def run(self, skillset, root: dict) -> None:
        self.run_many(skillset, [root])

    @classmethod
    def check_supported(cls, skillset):
        from ..exceptions import FeatureNotSupportedError
        for skill in skillset.skills:
            kind = skill.odata_type.rsplit(".", 1)[-1]
            if kind.endswith("Skill") and callable(getattr(cls, "_" + kind, None)):
                continue
            raise FeatureNotSupportedError(
                f"skill {skill.odata_type}", "Call Azure AI services from a WebApiSkill or a Fabric notebook.")

    def run_many(self, skillset, roots: List[dict], *, use_cache=True):
        self.check_supported(skillset)
        staged = [(set(), {}) for _ in roots]
        kinds = [sk.odata_type.rsplit(".", 1)[-1] for sk in skillset.skills]
        # With any Web API skill, cache reads are disabled for the whole skillset. A later custom skill
        # may consume an unvalidated old entry, and a cache-triggered no-cache retry reruns the whole
        # row, including an earlier custom skill; the SDK has no replay contract for custom skills.
        read_cache = use_cache and "WebApiSkill" not in kinds
        for n, sk in enumerate(skillset.skills):
            ctx = _parts(sk.context or "/document")
            insts = [(i, node) for i, root in enumerate(roots) for node, _ in _instances(root, ctx)]
            if not insts:
                continue
            ins = [{i.name: self._input(roots[r], node, ctx, i) for i in sk.inputs} for r, node in insts]
            kind = kinds[n]
            outs = getattr(self, "_" + kind)
            if kind == "AzureOpenAIEmbeddingSkill":
                observations = {}
                results = outs(sk, ins, use_cache=read_cache, observations=observations)
                for pos, (fp, vector, reused) in observations.items():
                    hits, writes = staged[insts[pos][0]]
                    if reused:
                        hits.add(fp)
                    else:
                        writes[fp] = vector
            else:
                results = outs(sk, ins)
            required = {o.name for o in sk.outputs}
            if len(results) != len(insts) or any(not isinstance(r, dict) or not required.issubset(r) for r in results):
                raise ValueError("skill response does not contain one complete output per input")
            for (_, node), res in zip(insts, results):
                for o in sk.outputs:
                    if o.name in res and isinstance(node, dict):
                        node[o.target_name] = _wrap(res[o.name])
        return staged

    def _input(self, root, node, ctx, i):
        if i.inputs:
            return {x.name: self._input(root, node, ctx, x) for x in i.inputs}
        if i.source is None:
            return None
        if i.source.startswith("="):
            return eval_condition(i.source, lambda p: _get(root, node, ctx, p))
        return _get(root, node, ctx, i.source)

    def _SplitSkill(self, sk, ins):
        return [{"textItems": split_text(x.get("text") or "", sk.text_split_mode, int(sk.maximum_page_length or 2000),
                                         int(sk.page_overlap_length or 0), int(sk.maximum_pages_to_take or 0),
                                         sk.unit or "characters")} for x in ins]

    def _AzureOpenAIEmbeddingSkill(self, sk, ins, *, use_cache=True, observations=None):
        texts = [x.get("text") or "" for x in ins]
        vecs: List[Optional[List[float]]] = [None] * len(texts)
        todo = [i for i, t in enumerate(texts) if t.strip()]
        skill_dim = int(sk.dimensions) if sk.dimensions else None
        dim = skill_dim

        def validate(vector, expected):
            if isinstance(vector, (str, bytes, dict)):
                raise ValueError("embedding response must contain numeric vectors")
            values = list(vector)
            if (not values or (expected is not None and len(values) != expected) or
                    any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x) for x in values)):
                raise ValueError("embedding response contains an invalid vector")
            _float32_vector(values)
            return [float(x) for x in values]

        fps: Dict[int, str] = {}
        reused = set()
        if self.cache is not None and todo:
            from .embedding_cache import fingerprint
            fps = {i: fingerprint(sk, texts[i]) for i in todo}
            if use_cache:
                hit = self.cache.get_many(fps.values())
                for i in todo:
                    if fps[i] in hit:
                        try:
                            # Without a declared width, an old entry must not decide the provider's width;
                            # destination validation rejects a stale width and retries without the cache.
                            vecs[i] = validate(hit[fps[i]], skill_dim)
                        except (TypeError, ValueError, OverflowError):
                            continue  # A malformed old entry is a miss, not a permanent failure.
                        reused.add(i)
            self.embeddings_reused += len(reused)
            todo = [i for i in todo if vecs[i] is None]
        # identical chunks inside the batch are embedded once
        first: Dict[str, int] = {}
        dupes: Dict[int, int] = {}
        uniq = []
        for i in todo:
            k = texts[i]
            if k in first:
                dupes[i] = first[k]
            else:
                first[k] = i
                uniq.append(i)
        todo = uniq
        for b in range(0, len(todo), 16):
            idxs = todo[b:b + 16]
            batch = [texts[i] for i in idxs]
            if self.embedder is not None:
                out = self.embedder(batch, sk)
            else:
                from ..identity import cognitive_headers
                url = (f"{sk.resource_url.rstrip('/')}/openai/deployments/{sk.deployment_name}/embeddings"
                       f"?api-version={sk.api_version or '2024-10-21'}")
                body = {"input": batch}
                if sk.dimensions:
                    body["dimensions"] = int(sk.dimensions)
                r = self.http.send("POST", url, cognitive_headers(self.cred, url), json_body=body).json()
                records = _response_records(r, "data", "index", list(range(len(idxs))))
                out = [d["embedding"] for d in records]
            out = list(out)
            if len(out) != len(idxs):
                raise ValueError("embedding response count does not match its inputs")
            for i, vector in zip(idxs, out):
                vecs[i] = validate(vector, dim)
                dim = len(vecs[i])
            self.embeddings_created += len(idxs)
        for i, j in dupes.items():
            vecs[i] = vecs[j]
        if observations is not None:
            observations.update({i: (fp, vecs[i], i in reused) for i, fp in fps.items()})
        return [{"embedding": v} for v in vecs]

    def _WebApiSkill(self, sk, ins):
        from ..identity import auth_headers
        scope = skill_target(sk.uri, sk.auth_resource_id, self.allowed_skill_destinations)
        h = custom_headers(sk.http_headers, has_token=scope is not None)
        if scope:
            if not callable(getattr(self.cred, "token", None)):
                raise ValueError("custom skill token audience requires an SDK token credential")
            h.update(auth_headers(self.cred, scope))
        out: List[dict] = []
        bs = int(sk.batch_size or 10)
        if bs < 1:
            raise ValueError("web API skill batch size must be positive")
        for b in range(0, len(ins), bs):
            vals = [{"recordId": str(b + j), "data": x} for j, x in enumerate(ins[b:b + bs])]
            r = self.http.send(sk.http_method or "POST", sk.uri, h, json_body={"values": vals}).json()
            for v in _response_records(r, "values", "recordId", [record["recordId"] for record in vals]):
                if v.get("errors"):
                    raise HttpResponseError("web API skill returned a record error")
                if not isinstance(v.get("data"), dict):
                    raise ValueError("web API skill record is missing its data object")
                out.append(v["data"])
        return out

    def _ShaperSkill(self, sk, ins):
        return [{"output": x} for x in ins]

    def _MergeSkill(self, sk, ins):
        res = []
        for x in ins:
            text, items, offs = x.get("text") or "", x.get("itemsToInsert") or [], x.get("offsets")
            if offs:
                for o, it in sorted(zip(offs, items), key=lambda p: -int(p[0])):
                    text = text[:int(o)] + sk.insert_pre_tag + str(it) + sk.insert_post_tag + text[int(o):]
            else:
                text = text + "".join(sk.insert_pre_tag + str(it) + sk.insert_post_tag for it in items)
            res.append({"mergedText": text})
        return res

    def _ConditionalSkill(self, sk, ins):
        return [{"output": x.get("whenTrue") if x.get("condition") else x.get("whenFalse")} for x in ins]


def _response_records(response, collection, id_field, expected):
    records = response.get(collection) if isinstance(response, dict) else None
    if not isinstance(records, list) or len(records) != len(expected):
        raise ValueError("skill response count does not match its inputs")
    ids, found = set(expected), {}
    for record in records:
        identity = record.get(id_field) if isinstance(record, dict) else None
        if type(identity) is not type(expected[0]) or identity not in ids or identity in found:
            raise ValueError("skill response has a duplicate, unknown, or malformed record ID")
        found[identity] = record
    return [found[i] for i in expected]


def _float32_vector(values):
    try:
        return struct.pack(f"={len(values)}f", *values)
    except (OverflowError, struct.error):
        raise ValueError("vector contains values outside float32") from None


# =========================================================================== projections
def project(skillset, root: dict, parent_key: str, index_of: Callable[[str], Any]) -> Dict[str, List[dict]]:
    """target index -> child documents for one enriched parent."""
    out: Dict[str, List[dict]] = {}
    proj = skillset.index_projection if skillset is not None else None
    for sel in (proj.selectors if proj else []):
        ctx = _parts(sel.source_context)
        vector_names = {f.name for f in index_of(sel.target_index_name).vector_fields()}
        # Missing or malformed arrays are not valid empty projections.
        for i, (node, cp) in enumerate(_instances(root, ctx, require_path=True)):
            d = {m.name: _get(root, node, ctx, m.source, default=_MISSING if m.name in vector_names else None)
                 for m in sel.mappings}
            if any(v is _MISSING for v in d.values()):
                raise ValueError("projected vector mapping did not resolve; use explicit null for no vector")
            d[sel.parent_key_field_name] = parent_key
            d["__fvs_key"] = f"{parent_key}_{'_'.join(cp) or str(i)}".replace("/", "_")
            out.setdefault(sel.target_index_name, []).append(d)
    return out


def skip_parents(skillset) -> bool:
    proj = skillset.index_projection if skillset is not None else None
    return bool(proj and proj.selectors and getattr(proj.parameters, "projection_mode", None) != "includeIndexingParentDocuments")


def _validate_vector_fields(doc, index):
    from .._engines.engine import _prepare_vector

    valid = set()
    for field in index.vector_fields():
        value = doc.get(field.name)
        if value is not None:
            if (isinstance(value, (str, bytes, dict))
                    or any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x) for x in value)):
                raise ValueError(f"invalid vector for index field {field.name}")
            _, metric, _ = _prepare_vector(index, field, value)
            packed = _float32_vector(value)
            if metric == "cosine" and not any(x for x, in struct.iter_unpack("=f", packed)):
                raise ValueError(f"{field.name}: cosine vector is zero in float32")
            valid.add(tuple(value))
    return valid


# =========================================================================== run
def run_indexer(ix, ds, skillset, index_of: Callable[[str], Any], client_of: Callable[[str], Any], state: dict,
                http, cred, *, kusto_factory=None, embedder=None, batch_size: int = 100, cache=None,
                rows_per_batch: Optional[int] = None, delta_reader=None, allowed_skill_destinations=None,
                skip_cache_reads=False) -> dict:
    """One incremental run. Returns the execution record (also appended to state['history'])."""
    t0 = datetime.now(timezone.utc)
    cfg = dict((ix.parameters or {}).get("configuration", {}) if isinstance(ix.parameters, dict) else {})
    max_failed = int((ix.parameters or {}).get("max_failed_items", 0) if isinstance(ix.parameters, dict) else 0)
    warnings: List[str] = []
    errors: List[dict] = []
    target = index_of(ix.target_index_name)
    key = target.key_field.name
    if any(m.target_field_name == key for m in ix.output_field_mappings or ()):
        raise ValueError("output field mappings cannot target the document key")

    def row_key(rec):
        try:
            value = apply_field_mappings(rec, ix.field_mappings, target).get(key)
            return str(value) if value not in (None, "") else None
        except Exception:  # The pipeline's per-item mapping error path owns this failure.
            return None

    reader = Reader(ds, http, cred, kusto_factory=kusto_factory, delta_reader=delta_reader,
                    parsing_mode=cfg.get("parsing_mode", "default"),
                    delimiter=cfg.get("delimited_text_delimiter", ","), warnings=warnings,
                    track_file_mtime=cfg.get("fabric_file_last_modified_tracking") is True, row_key=row_key)
    runner = SkillRunner(http, cred, embedder, cache=cache, allowed_skill_destinations=allowed_skill_destinations)
    rows_per_batch = int(rows_per_batch or cfg.get("fabric_rows_per_batch", 50))
    pending: Dict[str, List[Tuple[int, Any, str, dict]]] = {}
    pending_parents: Dict[str, int] = {}
    cache_writes = {}
    initial = state.get("tracking")
    item_count = 0
    failed_rows = set()
    write_failed = False

    def over_limit():
        return max_failed != -1 and len(failed_rows) > max_failed

    def write(name, rows, send):
        nonlocal write_failed
        by_key = {}
        batch_error = None
        try:
            for result in send([a for _, _, _, a in rows]):
                by_key.setdefault(str(result.key), []).append(result)
        except Exception as e:  # outcome may be partial; replay from the original checkpoint
            batch_error = f"{type(e).__name__}: {e}"
        for row, pk, key_value, action in rows:
            matches = by_key.get(key_value, [])
            if batch_error is None and len(matches) == 1 and matches[0].succeeded is True:
                continue
            failed_rows.add(row)
            write_failed = True
            error = {"key": key_value, "source_key": pk, "index_name": name, "action": action["@search.action"]}
            if batch_error is None and len(matches) == 1 and matches[0].succeeded is False:
                r = matches[0]
                error.update(kind="write_failed", message=r.error_message or "write failed", status=r.status_code)
            else:
                error.update(kind="write_unconfirmed", message=batch_error or "missing or ambiguous write result")
            errors.append(error)
        return not write_failed

    def flush(force=False):
        if write_failed:
            pending.clear()
            return
        for name, acts in list(pending.items()):
            if force or len(acts) >= batch_size:
                del pending[name]
                if not write(name, acts, lambda actions: client_of(name).index_documents(_Batch(actions))):
                    pending.clear()
                    return
        live_rows = {row for acts in pending.values() for row, _, _, _ in acts}
        for parent, row in list(pending_parents.items()):
            if row not in live_rows:
                del pending_parents[parent]

    def fail(row, pk, message):
        failed_rows.add(row)
        errors.append({"key": pk, "kind": "source_failed", "message": message})

    def process(group):
        nonlocal item_count, write_failed
        prepared = []
        for row, rec, deleted in group:
            try:
                doc = apply_field_mappings(rec, ix.field_mappings, target)
            except Exception as e:
                fail(row, rec.get(key), f"{type(e).__name__}: {e}")
                if over_limit():
                    break
                continue
            pk = doc.get(key)
            if pk in (None, ""):
                fail(row, None, "record has no key after field mappings")
                if over_limit():
                    break
                continue
            item_count += 1
            root = None
            if not deleted and skillset is not None:
                root = _wrap({**rec, **doc})
            prepared.append([row, deleted, doc, pk, root, None, None])
        enriched = [p for p in prepared if p[4] is not None]
        if enriched:
            try:
                roots = [deepcopy(p[4]) for p in enriched]
                staged = runner.run_many(skillset, roots, use_cache=not skip_cache_reads)
                for p, root, cache_info in zip(enriched, roots, staged):
                    p[6] = (root, cache_info)
            except Exception:  # noqa: BLE001 - isolate the failing rows, like AI Search per-document errors
                for p in enriched:
                    reused = runner.embeddings_reused
                    try:
                        root = deepcopy(p[4])
                        p[6] = (root, runner.run_many(skillset, [root], use_cache=not skip_cache_reads)[0])
                    except ValueError as e:
                        if runner.embeddings_reused == reused:
                            p[5] = e
                            continue
                        # The failed attempt used cache entries; recompute this row once without them.
                        runner.embeddings_reused = reused
                        try:
                            root = deepcopy(p[4])
                            p[6] = (root, runner.run_many(skillset, [root], use_cache=False)[0])
                        except Exception as retry_error:  # noqa: BLE001
                            p[5] = retry_error
                    except Exception as e:  # noqa: BLE001
                        p[5] = e

        def documents(doc, root, pk):
            parent = dict(doc)
            children = {}
            if root is not None:
                parent_vectors = {f.name for f in target.vector_fields()}
                for m in ix.output_field_mappings or []:
                    value = _get(root, root, [], m.source_field_name,
                                 default=_MISSING if m.target_field_name in parent_vectors else None)
                    if value is _MISSING:
                        raise ValueError("output vector mapping did not resolve; use explicit null for no vector")
                    parent[m.target_field_name] = apply_mapping_function(m.mapping_function, value)
                children = project(skillset, root, str(pk), index_of)
            valid = _validate_vector_fields(parent, target) if not skip_parents(skillset) else set()
            for name, kids in children.items():
                child_index = index_of(name)
                for child in kids:
                    valid.update(_validate_vector_fields(child, child_index))
            return parent, children, valid

        for row, deleted, doc, pk, source_root, err, enrichment in prepared:
            if over_limit() or write_failed:
                return
            if err is not None:
                fail(row, pk, f"{type(err).__name__}: {err}")
                continue
            if str(pk) in pending_parents:
                # Preserve source order for repeated keys, including projection cleanup's reads.
                flush(force=True)
                if write_failed:
                    return
            row_actions = {}
            stale_actions = {}
            embeddings = {}
            try:
                children: Dict[str, List[dict]] = {}
                parent = None
                if not deleted:
                    root, (hits, candidates) = enrichment if enrichment is not None else (None, (set(), {}))
                    try:
                        parent, children, valid = documents(doc, root, pk)
                    except ValueError:
                        if not hits:
                            raise
                        # A shape-valid old cache hit can still be invalid for this destination.
                        root = deepcopy(source_root)
                        _, candidates = runner.run_many(skillset, [root], use_cache=False)[0]
                        parent, children, valid = documents(doc, root, pk)
                    embeddings = {fp: vector for fp, vector in candidates.items() if tuple(vector) in valid}
                if skillset is not None and skillset.index_projection is not None:
                    # Later rows must not overtake this row's cleanup, even if they use a different parent key.
                    flush(force=True)
                    if write_failed:
                        return
                    for sel in skillset.index_projection.selectors:
                        name = sel.target_index_name
                        child_index = index_of(name)
                        try:
                            stale = _stale_chunks(client_of(name), child_index, sel.parent_key_field_name, str(pk),
                                                  {c["__fvs_key"] for c in children.get(name, [])})
                        except Exception as e:
                            write_failed = True
                            fail(row, pk, f"could not read stale chunks: {type(e).__name__}: {e}")
                            break
                        for d in stale:
                            stale_key = str(d[child_index.key_field.name])
                            stale_actions.setdefault(name, {})[stale_key] = (
                                row, pk, stale_key, dict(d, **{"@search.action": "delete"}))
                    if write_failed:
                        return

                def queue(name, field, action):
                    row_actions.setdefault(name, []).append((row, pk, str(action[field]), action))

                for name, kids in children.items():
                    tkey = index_of(name).key_field.name
                    for c in kids:
                        c[tkey] = c.pop("__fvs_key")
                        queue(name, tkey, dict(c, **{"@search.action": "upload"}))
                if deleted:
                    queue(ix.target_index_name, key, {key: pk, "@search.action": "delete"})
                elif not skip_parents(skillset):
                    queue(ix.target_index_name, key, dict(parent, **{"@search.action": "mergeOrUpload"}))
            except Exception as e:  # noqa: BLE001 - per-document failure, like AI Search
                fail(row, pk, f"{type(e).__name__}: {e}")
                continue
            for name, actions in row_actions.items():
                for _, _, key_value, _ in actions:
                    # Do not clean up a key this same row just replaced.
                    if name in stale_actions:
                        stale_actions[name].pop(key_value, None)
            stale_actions = {name: entries for name, entries in stale_actions.items() if entries}
            for name, actions in row_actions.items():
                for act in actions:
                    acts = pending.setdefault(name, [])
                    if any(a[2] == act[2] for a in acts):
                        # A result only identifies a target key, not an individual action.
                        write(name, pending.pop(name),
                              lambda docs: client_of(name).index_documents(_Batch(docs)))
                        if write_failed:
                            return
                    pending.setdefault(name, []).append(act)
            if row_actions:
                pending_parents[str(pk)] = row
            flush(force=bool(stale_actions))
            if write_failed:
                return
            for name, entries in stale_actions.items():
                if not write(name, list(entries.values()), lambda actions: client_of(name).delete_documents(actions)):
                    return
            cache_writes.update(embeddings)

    group = []
    exhausted = False
    reader_failed = False
    records = enumerate(reader.read(initial))
    while True:
        try:
            row, (source, deleted) = next(records)
        except StopIteration:
            exhausted = True
            break
        except Exception as e:
            reader_failed = True
            errors.append({"kind": "reader_failed", "message": f"source read failed ({type(e).__name__})"})
            break
        group.append((row, source, deleted))
        if len(group) >= rows_per_batch:
            process(group)
            group = []
            if over_limit() or write_failed:
                break
    if group and not over_limit() and not write_failed:
        process(group)
    flush(force=True)
    clean = exhausted and not failed_rows and not write_failed and not reader_failed
    if clean and cache_writes and cache is not None:
        _publish_embeddings(cache, cache_writes, warnings)
    status = "success" if clean else "transientFailure"
    if clean and reader.tracking is not None:
        state["tracking"] = reader.tracking
    rec = {"status": status, "start_time": t0.isoformat(), "end_time": datetime.now(timezone.utc).isoformat(),
           "item_count": item_count, "failed_item_count": len(failed_rows) + int(reader_failed),
           "errors": errors[:100], "warnings": warnings[:100],
           "initial_tracking_state": None if initial is None else str(initial),
           "final_tracking_state": None if state.get("tracking") is None else str(state.get("tracking")),
           "fabric_embeddings_created": runner.embeddings_created, "fabric_embeddings_reused": runner.embeddings_reused}
    state.setdefault("history", []).insert(0, rec)
    state["history"] = state["history"][:20]
    return rec


# Longest `datetime.now(timezone.utc).isoformat()` the Eventhouse cache stamps on each record.
_CACHE_STAMP = "0000-00-00T00:00:00.000000+00:00"


def _request_bound(raw_bytes: int) -> int:
    # Covers the uncompressed JSON lines and zlib's worst-case deflate expansion plus the gzip wrapper.
    return raw_bytes + (raw_bytes >> 10) + 64


def _publish_embeddings(cache, entries: Dict[str, List[float]], warnings: List[str]) -> None:
    """Best-effort cache publication in requests bounded by the streaming-ingest limits."""
    from .._engines import engine as _engine

    limit, max_docs = _engine.INGEST_MAX_BYTES, _engine.INGEST_MAX_DOCS
    batch: Dict[str, List[float]] = {}
    size = skipped = failed = 0

    def send():
        nonlocal failed
        try:
            cache.put_many(batch)
        except Exception:  # noqa: BLE001 - a cache miss costs re-embedding, not correctness
            failed += len(batch)

    for fp, vector in entries.items():
        # Same compact, ASCII-escaped encoding as the ingest request; one newline per record.
        n = len(json.dumps({"h": fp, "v": vector, "at": _CACHE_STAMP}, separators=(",", ":"), default=str)) + 1
        if _request_bound(n) > limit:
            skipped += 1
            continue
        if batch and (_request_bound(size + n) > limit or len(batch) >= max_docs):
            send()
            batch, size = {}, 0
        batch[fp] = vector
        size += n
    if batch:
        send()
    if skipped or failed:
        warnings.append(f"embedding cache publication incomplete ({failed} failed, {skipped} too large); "
                        "future runs may need to re-embed")


class _Batch:
    def __init__(self, actions):
        self.actions = actions


def _stale_chunks(client, index, parent_field: str, parent_key: str, keep: set):
    """Find chunk documents of a parent that the new run no longer produces."""
    pf = next((f for f in index.fields if f.name == parent_field), None)
    if pf is None or not pf.filterable:
        raise ValueError("projection parent field must be filterable")
    key = index.key_field.name
    flt = f"{parent_field} eq '" + parent_key.replace("'", "''") + "'"
    old = [r[key] for r in client.search(None, filter=flt, select=[key], top=1000)]
    if len(old) >= 1000:
        raise RuntimeError("stale chunk enumeration reached its safety limit")
    return [{key: k} for k in dict.fromkeys(old) if k not in keep]
