"""Thin Eventhouse (Kusto) REST client used by the SDK.

* POST {query_uri}/v1/rest/query   queries     (read-only header set)
* POST {query_uri}/v1/rest/mgmt    management commands (.create, .delete, .show)
* POST {query_uri}/v1/rest/ingest/{db}/{table}?streamFormat=MultiJSON&mappingName=...
                                   streaming ingestion for upload_documents

User input never becomes query text: the query vector travels as a declared query
parameter (`declare query_parameters(q:dynamic)`), which also lets Eventhouse reuse the
query plan; filter values are escaped by the filter compiler; identifiers are validated.
"""
from __future__ import annotations

import gzip
import json
import uuid
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import quote

from ._destinations import check_kusto_endpoint, kusto_audience
from ._errors import EventhouseQueryError
from ._http import HttpPipeline, response_request_id
from .credentials import KUSTO_SCOPE, TokenCache, auth_headers

Rows = List[Dict[str, Any]]


def vector_literal(vec: Sequence[float]) -> str:
    """dynamic([...]) with 7 significant digits: float32 precision, ~40% fewer bytes than repr()."""
    return "dynamic([" + ",".join(f"{float(v):.7g}" for v in vec) + "])"


def _tables(payload: dict, *, require_status=False, request_id=None) -> List[Rows]:
    def fail(message):
        raise EventhouseQueryError(message, status_code=502, request_id=request_id)

    def errors(value):
        return any(value.get(k) for k in ("error", "Error", "Errors", "OneApiErrors", "HasErrors", "Cancelled"))

    if not isinstance(payload, dict) or errors(payload) or not isinstance(payload.get("Tables"), list):
        fail("Eventhouse returned an invalid or incomplete response")

    tables = []
    try:
        for t in payload["Tables"]:
            columns = t["Columns"]
            cols = [c["ColumnName"] for c in columns]
            rows = t["Rows"]
            if errors(t) or not isinstance(columns, list) or any(not isinstance(c, str) for c in cols) \
                    or not isinstance(rows, list) or len(set(cols)) != len(cols) \
                    or any(not isinstance(r, list) or len(r) != len(cols) for r in rows):
                fail("Eventhouse returned an invalid result table")
            tables.append((cols, rows, t.get("TableName")))
    except (AttributeError, KeyError, TypeError):
        fail("Eventhouse returned an invalid result table")

    status, keep = set(), None
    if tables and tables[-1][0][:2] == ["Ordinal", "Kind"]:
        keep = []
        for ordinal, kind, *_ in tables[-1][1]:
            if kind not in ("QueryStatus", "QueryResult"):
                continue
            if type(ordinal) is not int or not 0 <= ordinal < len(tables) - 1:
                fail("Eventhouse returned an invalid table of contents")
            if kind == "QueryStatus":
                status.add(ordinal)
            elif kind == "QueryResult":
                keep.append(ordinal)
    for i, (_, _, name) in enumerate(tables):
        if name == "QueryStatus":
            status.add(i)
    if keep is not None and (len(set(keep)) != len(keep) or status.intersection(keep)):
        fail("Eventhouse returned an invalid table of contents")
    if require_status and not status:
        fail("Eventhouse did not report query completion status")
    for i in status:
        cols, rows, _ = tables[i]
        if "Severity" not in cols:
            fail("Eventhouse returned an invalid query status")
        severity = cols.index("Severity")
        for row in rows:
            value = row[severity]
            if type(value) is not int or not 0 <= value <= 6:
                fail("Eventhouse returned an invalid query status")
            if value <= 2:
                fail("Eventhouse reported a partial or failed query")

    selected = keep if keep is not None else [i for i, (cols, _, _) in enumerate(tables)
                                               if cols[:2] != ["Ordinal", "Kind"]]
    selected = [i for i in selected if i not in status]
    if require_status and not selected:
        fail("Eventhouse did not return a query result table")
    return [[dict(zip(tables[i][0], row)) for row in tables[i][1]] for i in selected]


class KustoConnection:
    def __init__(self, query_uri: str, database: str, credential: TokenCache, pipeline: HttpPipeline,
                 audience: Optional[str] = None, app_name: str = "fabric-vecsearch-preview",
                 server_timeout: str = "00:01:00"):
        self._uri = check_kusto_endpoint(query_uri)
        self._scope = kusto_audience(self._uri, audience, KUSTO_SCOPE)
        self.db = database
        self.cred = credential
        self.http = pipeline
        self.app = app_name
        self.server_timeout = server_timeout

    @property
    def uri(self):
        return self._uri

    @property
    def scope(self):
        return self._scope

    def _headers(self, credential: Optional[TokenCache], extra: Optional[Dict[str, str]] = None):
        cred = self.cred if credential is None else credential
        if not callable(getattr(cred, "token", None)):
            raise ValueError("Kusto REST requires a token credential")
        h = {"x-ms-app": self.app, "Content-Type": "application/json; charset=utf-8"}
        h.update(auth_headers(cred, self.scope))
        h.update(extra or {})
        return h

    def _props(self, parameters: Optional[Dict[str, str]], options: Optional[Dict[str, Any]]) -> str:
        opts = {"servertimeout": self.server_timeout}
        opts.update(options or {})
        return json.dumps({"Options": opts, "Parameters": parameters or {}})

    def query(self, csl: str, parameters: Optional[Dict[str, str]] = None, options: Optional[Dict[str, Any]] = None,
              credential: Optional[TokenCache] = None, request_id: Optional[str] = None) -> List[Rows]:
        rid = request_id or f"fvs.query;{uuid.uuid4()}"
        opts = dict(options or {}, deferpartialqueryfailures=True)
        body = {"db": self.db, "csl": csl, "properties": self._props(parameters, opts)}
        r = self.http.send("POST", self.uri + "/v1/rest/query", self._headers(credential, {"x-ms-readonly": "true"}),
                           json_body=body, request_id=rid)
        try:
            payload = r.json()
        except ValueError as e:
            raise EventhouseQueryError("Eventhouse returned invalid query data", status_code=502,
                                       request_id=response_request_id(r, rid)) from e
        return _tables(payload, require_status=True, request_id=response_request_id(r, rid))

    def mgmt(self, csl: str, credential: Optional[TokenCache] = None) -> List[Rows]:
        body = {"db": self.db, "csl": csl, "properties": self._props(None, None)}
        rid = f"fvs.mgmt;{uuid.uuid4()}"
        r = self.http.send("POST", self.uri + "/v1/rest/mgmt", self._headers(credential), json_body=body,
                           request_id=rid, retryable=False)
        return _tables(r.json(), request_id=response_request_id(r, rid))

    def ingest_stream(self, table: str, records: List[dict], mapping_name: str,
                      credential: Optional[TokenCache] = None) -> None:
        payload = "\n".join(json.dumps(r, separators=(",", ":"), default=str) for r in records).encode("utf-8")
        url = (f"{self.uri}/v1/rest/ingest/{quote(self.db)}/{quote(table)}"
               f"?streamFormat=MultiJSON&mappingName={quote(mapping_name)}")
        h = self._headers(credential, {"Content-Encoding": "gzip", "Content-Type": "application/json"})
        self.http.send("POST", url, h, body=gzip.compress(payload, compresslevel=5),
                       request_id=f"fvs.ingest;{uuid.uuid4()}", retryable=False)
