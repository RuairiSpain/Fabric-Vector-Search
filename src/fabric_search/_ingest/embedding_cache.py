"""Embedding reuse for indexer runs (the Fabric counterpart of the AI Search indexer cache).

Every chunk sent to an embedding skill is fingerprinted with SHA-256 over
    skill type | resource URL | deployment | model | dimensions | exact text.
If the fingerprint is already in the cache, the stored vector is reused and the model is not called.
Because the model settings are part of the fingerprint, changing the embedding model, deployment or
dimensions can never reuse a stale vector: every chunk misses and is embedded again. Unchanged rows
(and unchanged chunks of edited rows) cost no embedding calls, even after reset_indexer / a rebuild.

The cache lives in a KQL table next to the index (default "<indexer>_embcache"):
    h:string (namespaced fingerprint), v:dynamic (vector), at:datetime (written)
Cache reset changes the namespace without deleting physical rows.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

from .._engines.kql import q, s

CACHE_MAPPING = "FvsEmbCacheMapping"


def fingerprint(skill, text: str) -> str:
    parts = [str(getattr(skill, "odata_type", "") or "").rsplit(".", 1)[-1],
             str(getattr(skill, "resource_url", "") or getattr(skill, "uri", "") or "").rstrip("/").lower(),
             str(getattr(skill, "deployment_name", "") or ""), str(getattr(skill, "model_name", "") or ""),
             str(getattr(skill, "dimensions", "") or ""), text]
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

def default_cache_table(indexer_name: str) -> str:
    return f"{indexer_name}_embcache"


class _NamespacedCache:
    """Keep generations in the existing table without looking up or deleting obsolete entries."""

    def __init__(self, inner, namespace):
        self.inner, self.namespace = inner, namespace

    def _key(self, fingerprint):
        return hashlib.sha256(f"{self.namespace}:{fingerprint}".encode("ascii")).hexdigest()

    def get_many(self, hashes):
        keys = {self._key(h): h for h in hashes}
        return {keys[k]: v for k, v in self.inner.get_many(keys).items() if k in keys}

    def put_many(self, items):
        self.inner.put_many({self._key(k): v for k, v in items.items()})


def open_cache(conn, indexer, override=None, *, namespace=None):
    """The cache for an indexer, or None when the indexer has no cache configured."""
    cache = override
    if cache is None:
        c = getattr(indexer, "cache", None)
        if c is None or getattr(c, "fabric_reuse_embeddings", True) is False:
            return None
        cache = KustoEmbeddingCache(conn, getattr(c, "fabric_table", None) or default_cache_table(indexer.name))
    return _NamespacedCache(cache, namespace) if namespace is not None else cache


__all__ = ["fingerprint", "MemoryEmbeddingCache", "KustoEmbeddingCache", "open_cache", "default_cache_table"]
