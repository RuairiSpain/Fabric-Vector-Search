"""Reads every record of a DataSource: OneLake files, Azure Storage, Lakehouse and Eventhouse tables.

Files: txt md csv json xml html htm docx pptx, and pdf with the pypdf package."""
from __future__ import annotations

import base64
import csv
import email.utils
import io
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import timezone
from typing import Callable, Iterator, List, Optional
from urllib.parse import quote

from .._destinations import ONELAKE, STORAGE_SCOPE, storage_origin

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".xml", ".log", ".yaml", ".yml", ".tsv", ".jsonl"}
DOCUMENT_KEY = "metadata_document_key"      # of a record inside a file: <file url>#<position>
ROWS_PER_QUERY = 20_000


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


# =========================================================================== tables and files
class Reader:
    """read() yields one dict per source record.

    kusto_factory  fn(endpoint or None, database or None) -> KustoConnection
    delta_reader   fn(workspace, lakehouse, table) -> iterable of dicts, in place of Spark or deltalake
    key_column     source column of the document key; large Eventhouse tables are read in slices of it"""

    def __init__(self, source, http, cred, *, kusto_factory: Optional[Callable] = None,
                 delta_reader: Optional[Callable] = None, key_column: Optional[str] = None,
                 warnings: Optional[List[str]] = None):
        self.source, self.http, self.cred = source, http, cred
        self.kusto_factory, self.delta_reader, self.key_column = kusto_factory, delta_reader, key_column
        self.warnings = warnings if warnings is not None else []

    def read(self) -> Iterator[dict]:
        kind = self.source.kind
        if kind == "inline":
            rows = self.source.__dict__.get("_records")
            if rows is None:
                raise ValueError("the records of an inline data source are not stored; pass records= to build_index()")
        elif kind == "eventhouseTable":
            rows = self._eventhouse()
        elif kind == "lakehouseTable":
            s = self.source
            rows = (self.delta_reader or self._delta)(s.workspace, s.lakehouse, s.table)
        else:
            rows = self._files()
        for r in rows:
            r = dict(r)
            if not self._deleted(r):
                yield r

    def _deleted(self, record: dict) -> bool:
        col = self.source.delete_column
        return bool(col) and str(record.get(col)).lower() == str(self.source.delete_marker).lower()

    # ---------------------------------------------------------------- tables
    def _eventhouse(self) -> Iterator[dict]:
        from .._engines.kql import q
        from .where import check_where
        s = self.source
        conn = self.kusto_factory(s.endpoint, s.database)
        T = q(s.table)
        where = check_where(s.where)
        if where:
            schema = conn.query(f"{T} | getschema | project ColumnName")[0]
            if not schema:
                raise ValueError("where needs the schema of the source table")
            where = check_where(where, columns={r["ColumnName"] for r in schema})
        csl = T + (f" | where {where}" if where else "")
        slices = 1
        if self.key_column:
            total = int(conn.query(f"{csl} | count")[0][0]["Count"])
            slices = max(1, math.ceil(total / ROWS_PER_QUERY))
        for i in range(slices):
            part = f" | where hash(tostring({q(self.key_column)}), {slices}) == {i}" if slices > 1 else ""
            yield from conn.query(csl + part, options={"notruncation": True})[0]

    def _delta(self, workspace: str, lakehouse: str, table: str) -> Iterator[dict]:
        from .._indexing.stores.onelake import tables_uri
        uri = f"{tables_uri(workspace, lakehouse)}/{table.replace('.', '/')}"
        spark = active_spark()
        if spark is not None:
            return (r.asDict(recursive=True) for r in spark.read.format("delta").load(uri).toLocalIterator())
        try:
            from deltalake import DeltaTable
        except ImportError as e:
            raise ImportError("reading a Lakehouse table needs a Spark session, the deltalake package "
                              "(fabric-search[delta]) or delta_reader=") from e
        if not callable(getattr(self.cred, "token", None)):
            raise ValueError("reading a Lakehouse table needs a token credential")
        options = {"bearer_token": self.cred.token(STORAGE_SCOPE), "use_fabric_endpoint": "true"}
        batches = DeltaTable(uri, storage_options=options).to_pyarrow_dataset().to_batches()
        return (row for b in batches for row in b.to_pylist())

    # ---------------------------------------------------------------- files
    def _headers(self):
        from ..identity import auth_headers
        if not callable(getattr(self.cred, "token", None)):
            raise ValueError("reading OneLake and Azure Storage needs a token credential")
        h = auth_headers(self.cred, STORAGE_SCOPE)
        h["x-ms-version"] = "2023-11-03"
        return h

    def _list(self) -> Iterator[dict]:
        s = self.source
        path = (s.path or "").strip("/")
        host = storage_origin(ONELAKE if s.kind == "oneLakeFiles" else s.endpoint,
                              {"oneLakeFiles": "onelake", "adlsGen2": "adlsgen2", "azureBlob": "azureblob"}[s.kind])
        if s.kind == "azureBlob":
            container, _, prefix = path.partition("/")
            marker = ""
            while True:
                url = f"{host}/{quote(container)}?restype=container&comp=list&prefix={quote(prefix)}" + \
                      (f"&marker={quote(marker)}" if marker else "")
                root = ET.fromstring(self.http.send("GET", url, self._headers()).body)
                for b in root.iter("Blob"):
                    props = b.find("Properties")
                    yield {"name": b.findtext("Name"), "url": f"{host}/{quote(container)}/{quote(b.findtext('Name'))}",
                           "last_modified": props.findtext("Last-Modified"),
                           "size": int(props.findtext("Content-Length") or 0)}
                marker = root.findtext("NextMarker") or ""
                if not marker:
                    return
        if s.kind == "oneLakeFiles":
            filesystem, directory = s.workspace, f"{s.lakehouse}/Files/{path}".rstrip("/")
        else:
            filesystem, _, directory = path.partition("/")
        token = ""
        while True:
            url = f"{host}/{quote(filesystem)}?resource=filesystem&recursive=true&directory={quote(directory)}" + \
                  (f"&continuation={quote(token)}" if token else "")
            r = self.http.send("GET", url, self._headers())
            for p in (r.json() or {}).get("paths", []):
                if str(p.get("isDirectory", "false")).lower() == "true":
                    continue
                yield {"name": p["name"], "url": f"{host}/{quote(filesystem)}/{quote(p['name'])}",
                       "last_modified": p["lastModified"], "size": int(p.get("contentLength") or 0)}
            token = r.headers.get("x-ms-continuation", "")
            if not token:
                return

    def _files(self) -> Iterator[dict]:
        s = self.source
        for f in self._list():
            modified = email.utils.parsedate_to_datetime(f["last_modified"]).astimezone(timezone.utc)
            meta = {"metadata_storage_path": f["url"], "metadata_storage_name": f["name"].rsplit("/", 1)[-1],
                    "metadata_storage_last_modified": modified.isoformat().replace("+00:00", "Z"),
                    "metadata_storage_size": f["size"]}
            text = extract_text(f["name"], self.http.send("GET", f["url"], self._headers()).body, self.warnings)
            if text is None:
                continue
            if s.parsing_mode == "default":
                yield dict(meta, content=text, **{DOCUMENT_KEY: f["url"]})
                continue
            for i, rec in enumerate(parse_records(f["name"], text, s.parsing_mode, s.delimiter)):
                if not isinstance(rec, dict):
                    raise ValueError("structured source records must be objects")
                yield dict(meta, **{DOCUMENT_KEY: f"{f['url']}#{i}"}, **rec)


def active_spark():
    try:
        from pyspark.sql import SparkSession  # type: ignore
        return SparkSession.getActiveSession()
    except Exception:  # noqa: BLE001 - not in a Spark runtime
        return None


# =========================================================================== field mappings
def apply_mapping_function(name, p, v):
    if name is None or v is None:
        return v
    p = p or {}
    if name == "base64Encode":
        s = base64.urlsafe_b64encode(str(v).encode()).decode()
        return s.rstrip("=")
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


def apply_field_mappings(record: dict, mappings) -> dict:
    """The record plus the mapped columns."""
    out = dict(record)
    for m in mappings or []:
        out[m.target] = apply_mapping_function(m.function, m.parameters, record.get(m.source))
    return out


def file_key(record: dict) -> Optional[str]:
    """Key of a file record when no column gives one: the URL-safe base64 of its location."""
    src = record.get(DOCUMENT_KEY)
    return base64.urlsafe_b64encode(str(src).encode()).decode().rstrip("=") if src is not None else None
