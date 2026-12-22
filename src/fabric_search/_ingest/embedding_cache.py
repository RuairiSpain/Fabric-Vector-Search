"""Reuse of embeddings between builds.

Every chunk sent to an embedding skill is fingerprinted with SHA-256 over
    endpoint | deployment | model | dimensions | exact text.
If the fingerprint is already in the cache, the stored vector is reused and the model is not called.
Because the model settings are part of the fingerprint, changing the embedding model, deployment or
dimensions can never reuse a stale vector: every chunk misses and is embedded again. Unchanged rows
(and unchanged chunks of edited rows) cost no embedding calls.

The cache is a KQL table next to the index, "<index>_embcache":
    h:string (fingerprint), v:dynamic (vector), at:datetime (written)
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Dict, Iterable, List

from .._engines.kql import q, s

CACHE_MAPPING = "FvsEmbCacheMapping"


def fingerprint(skill, text: str) -> str:
    parts = ["1", skill.endpoint.rstrip("/").lower(), skill.deployment, skill.model or "",
             str(skill.dimensions or ""), text]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


class MemoryEmbeddingCache:
    """In-process cache (tests, local runs)."""

    def __init__(self):
        self.data: Dict[str, List[float]] = {}

    def get_many(self, hashes: Iterable[str]) -> Dict[str, List[float]]:
        return {h: self.data[h] for h in hashes if h in self.data}

    def put_many(self, items: Dict[str, List[float]]) -> None:
        self.data.update(items)

    def clear(self) -> None:
        self.data.clear()


class KustoEmbeddingCache:
    """Cache table in the Eventhouse KQL database. One lookup per batch of rows (up to `lookup_size`
    fingerprints per query) and one streaming ingest per batch of new vectors."""

    def __init__(self, conn, table: str, *, lookup_size: int = 500):
        self.conn, self.table, self.lookup_size = conn, table, int(lookup_size)
        self._ready = False

    def setup(self) -> None:
        if self._ready:
            return
        T = q(self.table)
        self.conn.mgmt(f".create-merge table {T} (h:string, v:dynamic, at:datetime)")
        mapping = [{"column": c, "Properties": {"Path": f"$['{c}']"}} for c in ("h", "v", "at")]
        mj = json.dumps(mapping, separators=(",", ":"))
        self.conn.mgmt(f".create-or-alter table {T} ingestion json mapping {s(CACHE_MAPPING)} '{mj}'")
        self.conn.mgmt(f".alter-merge table {T} policy streamingingestion enable")
        self._ready = True

    def get_many(self, hashes: Iterable[str]) -> Dict[str, List[float]]:
        hs = [h for h in dict.fromkeys(hashes) if h and all(c in "0123456789abcdef" for c in h)]
        out: Dict[str, List[float]] = {}
        if not hs:
            return out
        self.setup()
        for i in range(0, len(hs), self.lookup_size):
            part = hs[i:i + self.lookup_size]
            lst = ",".join(f'"{h}"' for h in part)
            rows = self.conn.query(f"{q(self.table)} | where h in (dynamic([{lst}])) | summarize arg_max(at, v) by h"
                                   f" | project h, v")[0]
            for r in rows:
                v = r["v"]
                out[r["h"]] = json.loads(v) if isinstance(v, str) else v
        return out

    def put_many(self, items: Dict[str, List[float]]) -> None:
        if not items:
            return
        self.setup()
        now = datetime.now(timezone.utc).isoformat()
        self.conn.ingest_stream(self.table, [{"h": h, "v": v, "at": now} for h, v in items.items()], CACHE_MAPPING)


def cache_table(index_name: str) -> str:
    return f"{index_name}_embcache"


# Longest `datetime.now(timezone.utc).isoformat()` the Eventhouse cache stamps on each record.
_CACHE_STAMP = "0000-00-00T00:00:00.000000+00:00"


def _request_bound(raw_bytes: int) -> int:
    # Covers the uncompressed JSON lines and zlib's worst-case deflate expansion plus the gzip wrapper.
    return raw_bytes + (raw_bytes >> 10) + 64


def publish(cache, entries: Dict[str, List[float]], warnings: List[str]) -> None:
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


__all__ = ["fingerprint", "MemoryEmbeddingCache", "KustoEmbeddingCache", "cache_table", "publish"]
