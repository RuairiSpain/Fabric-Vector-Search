"""Minimal, fast HTTP pipeline (standard library only).

Why not urllib: it opens a new TCP + TLS connection per request (~20-60 ms extra in the
same region). This pipeline keeps one persistent connection per host per thread, asks for
gzip, retries throttling and transient failures with jittered backoff (honouring
Retry-After), and maps errors to the azure.core-style exception types.
"""
from __future__ import annotations

import gzip
import http.client
import json
import random
import socket
import ssl
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, Optional
from urllib.parse import urlsplit

_SECRET_HEADERS = ("authorization", "api-key", "x-ms-query-source-authorization", "ocp-apim-subscription-key")
_LOOPBACK = ("localhost", "127.0.0.1", "::1")


def check_secure(url: str, headers: Optional[Dict[str, str]]) -> None:
    """Refuse to send credentials over plain http, except to the local machine."""
    u = urlsplit(url)
    if u.scheme == "https" or (u.hostname or "").lower() in _LOOPBACK:
        return
    if any(k.lower() in _SECRET_HEADERS for k in (headers or {})):
        raise ValueError(f"refusing to send credentials over {u.scheme or 'an unknown scheme'}:// to "
                         f"{u.hostname!r}; use https")

from ._errors import (ClientAuthenticationError, HttpResponseError, RequestEntityTooLargeError,
                      ResourceExistsError, ResourceNotFoundError, ServiceRequestError)

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
USER_AGENT = "fabric-vecsearch-preview/0.9.0a1 (python)"


@dataclass
class Response:
    status: int
    headers: Dict[str, str]
    body: bytes

    def json(self):
        return json.loads(self.body.decode("utf-8")) if self.body else None

    def text(self) -> str:
        return self.body.decode("utf-8", "replace")


def _error_from(resp: Response, request_id: str) -> HttpResponseError:
    request_id = response_request_id(resp, request_id)
    if 300 <= resp.status < 400:
        return HttpResponseError("outbound redirects are not followed", status_code=resp.status,
                                 request_id=request_id)
    code, msg = None, resp.text()[:2000]
    try:
        j = resp.json() or {}
        err = j.get("error", j) if isinstance(j, dict) else {}
        if isinstance(err, dict):
            code = err.get("code") or err.get("@type")
            msg = err.get("@message") or err.get("message") or msg
    except Exception:
        pass
    cls = {401: ClientAuthenticationError, 403: ClientAuthenticationError, 404: ResourceNotFoundError,
           409: ResourceExistsError, 413: RequestEntityTooLargeError}.get(resp.status, HttpResponseError)
    return cls(msg, status_code=resp.status, error_code=code, request_id=request_id)


def response_request_id(resp: Response, fallback: str) -> str:
    headers = {k.lower(): v for k, v in resp.headers.items()}
    return (headers.get("x-ms-request-id") or headers.get("x-ms-activity-id")
            or headers.get("request-id") or fallback)


class HttpPipeline:
    """send(method, url, headers, body) with keep-alive, gzip, retries and error mapping.

    transport: trusted fn(method, url, headers, body) -> Response replacing the network.
    It must not follow redirects; return the original response including its status."""

    def __init__(self, timeout: float = 30.0, retries: int = 3, backoff: float = 0.4, max_backoff: float = 8.0,
                 transport: Optional[Callable[..., Response]] = None, verify_tls: bool = True):
        self.timeout, self.retries, self.backoff, self.max_backoff = timeout, retries, backoff, max_backoff
        self._transport = transport
        self._local = threading.local()
        self._pool_lock = threading.Lock()
        self._pools = []
        self._closed = False
        self._ctx = ssl.create_default_context() if verify_tls else ssl._create_unverified_context()  # noqa: S323
        self.stats = {"requests": 0, "retries": 0, "connections": 0}

    # ---------------------------------------------------------------- connections
    def _conn(self, scheme: str, netloc: str, fresh: bool = False):
        with self._pool_lock:
            return self._pooled_conn(scheme, netloc, fresh)

    def _pooled_conn(self, scheme, netloc, fresh):
        if self._closed:
            raise RuntimeError("HTTP pipeline is closed")
        pool = getattr(self._local, "pool", None)
        if pool is None:
            pool = self._local.pool = {}
            self._pools.append(pool)
        key = (scheme, netloc)
        c = pool.get(key)
        if c is None or fresh:
            if c is not None:
                c.close()
            if scheme == "https":
                c = http.client.HTTPSConnection(netloc, timeout=self.timeout, context=self._ctx)
            else:
                c = http.client.HTTPConnection(netloc, timeout=self.timeout)
            pool[key] = c
            self.stats["connections"] += 1
        return c

    def _once(self, method, url, headers, body, retryable=True) -> Response:
        if self._transport is not None:
            return self._transport(method, url, headers, body)
        u = urlsplit(url)
        path = u.path + ("?" + u.query if u.query else "")
        for attempt in range(2 if retryable else 1):
            conn = self._conn(u.scheme, u.netloc, fresh=attempt == 1)
            try:
                conn.request(method, path or "/", body=body, headers=headers)
                r = conn.getresponse()
                data = r.read()
                hdrs = {k.lower(): v for k, v in r.getheaders()}
                if hdrs.get("content-encoding") == "gzip":
                    data = gzip.decompress(data)
                if hdrs.get("connection", "").lower() == "close":
                    conn.close()
                    self._local.pool.pop((u.scheme, u.netloc), None)
                return Response(r.status, hdrs, data)
            except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError,
                    http.client.CannotSendRequest, http.client.ResponseNotReady):
                conn.close()
                if not retryable or attempt == 1:
                    raise
        raise AssertionError("unreachable")

    def send(self, method: str, url: str, headers: Optional[Dict[str, str]] = None, body=None,
             json_body=None, request_id: Optional[str] = None, *, retryable: bool = True) -> Response:
        if self._closed:
            raise RuntimeError("HTTP pipeline is closed")
        rid = request_id or str(uuid.uuid4())
        check_secure(url, headers)
        h = {"Accept": "application/json", "Accept-Encoding": "gzip", "Connection": "Keep-Alive",
             "User-Agent": USER_AGENT, "x-ms-client-request-id": rid}
        h.update(headers or {})
        if json_body is not None:
            body = json.dumps(json_body, separators=(",", ":"), default=str).encode("utf-8")
            h.setdefault("Content-Type", "application/json; charset=utf-8")
        if isinstance(body, str):
            body = body.encode("utf-8")
        last_exc: Optional[BaseException] = None
        retries = self.retries if retryable else 0
        for attempt in range(retries + 1):
            self.stats["requests"] += 1
            try:
                resp = self._once(method, url, h, body, retryable)
            except (OSError, socket.timeout, http.client.HTTPException) as e:
                last_exc = e
                resp = None
            if resp is not None and resp.status < 300:
                return resp
            if resp is not None and resp.status not in RETRY_STATUS:
                raise _error_from(resp, rid)
            if attempt == retries:
                break
            self.stats["retries"] += 1
            wait = min(self.max_backoff, self.backoff * (2 ** attempt)) * (0.5 + random.random() / 2)
            if resp is not None and resp.headers.get("retry-after"):
                try:
                    wait = min(self.max_backoff * 4, float(resp.headers["retry-after"]))
                except ValueError:
                    pass
            time.sleep(wait)
        if resp is not None:
            raise _error_from(resp, rid)
        raise ServiceRequestError(f"request to {urlsplit(url).netloc} failed: {last_exc}", request_id=rid)

    def send_stream(self, method: str, url: str, headers: Optional[Dict[str, str]] = None, json_body=None):
        """Yields response lines as they arrive (server-sent events). No retries once streaming."""
        if self._closed:
            raise RuntimeError("HTTP pipeline is closed")
        check_secure(url, headers)
        h = {"Accept": "text/event-stream", "User-Agent": USER_AGENT, "x-ms-client-request-id": str(uuid.uuid4())}
        h.update(headers or {})
        body = json.dumps(json_body, separators=(",", ":")).encode("utf-8") if json_body is not None else None
        if body is not None:
            h.setdefault("Content-Type", "application/json; charset=utf-8")
        if self._transport is not None:
            r = self._transport(method, url, h, body)
            if r.status >= 300:
                raise _error_from(r, h["x-ms-client-request-id"])
            yield from r.text().splitlines()
            return
        u = urlsplit(url)
        conn = (http.client.HTTPSConnection(u.netloc, timeout=self.timeout, context=self._ctx) if u.scheme == "https"
                else http.client.HTTPConnection(u.netloc, timeout=self.timeout))
        try:
            conn.request(method, u.path + ("?" + u.query if u.query else ""), body=body, headers=h)
            r = conn.getresponse()
            if r.status >= 300:
                raise _error_from(Response(r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()),
                                  h["x-ms-client-request-id"])
            while True:
                line = r.readline()
                if not line:
                    break
                yield line.decode("utf-8", "replace").rstrip("\r\n")
        finally:
            conn.close()

    def close(self):
        with self._pool_lock:
            self._closed = True
            for pool in self._pools:
                for c in list(pool.values()):
                    c.close()
                pool.clear()
            self._pools.clear()
