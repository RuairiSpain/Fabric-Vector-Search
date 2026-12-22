"""DeltaLakehouseStore: the Lakehouse store without Spark.

Implements fabric_search._indexing.stores.base.VectorStore, so VectorIndexManager (full index, partial
index, auto re-index policy, effort presets, warm start, validation) works unchanged:

    from fabric_search._indexing.manager import VectorIndexManager
    store = DeltaLakehouseStore(tables_uri("<workspace-id>", "<lakehouse-id>"), "docs",
                               writer_coordinator=coordinate_writer)
    mgr = VectorIndexManager(store, IndexConfig(metric="cosine"))
    mgr.full_index()

Differences from the Spark SparkLakehouseStore:
* runs in a Fabric *Python* notebook (single node, 2-64 vCores) - no Spark session to start or pay for
* reads with DuckDB over the Delta table's Arrow dataset, writes / merges / deletes with delta-rs
* math in Rust (fabric_search_native) when installed, else NumPy
* index rows are written sorted by cluster_id: no OPTIMIZE ZORDER pass
* compressed storage (vector_codec) with optional rescoring, and Matryoshka truncation

Sidecar tables use the same names as the Spark store (<src>_vecindex_v<N>, <src>_veccentroids_v<N>,
<src>_vecstate, <src>_veclog) plus <src>_veccodec_v<N>. With vector_codec="float32" the index table
has the same `embedding array<float>` column as the Spark store; other codecs use a `code binary`
column (and `rescore binary` when keep_original is set), which only fabric_search._native can decode.

Deletion vectors: delta-rs cannot write to tables with deletion vectors. Index tables are created
by this store with delta.enableDeletionVectors=false. The SOURCE table is only read; preflight()
reports whether it uses deletion vectors (see docs/08-limitations-and-risks.md).
"""
from __future__ import annotations

import json
import math
import threading
import time
import uuid
import warnings
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import Callable, Iterator, Optional, Tuple

import numpy as np

from ..state import IndexState, to_json, utcnow
from .base import IndexBusyError, StaleStateError, VectorStore
from ..vectors import l2_normalize

from ..._native import kernels as K
from ..._native._backend import backend_info, configure_threads
from ..codecs import Codec, rescore_codec
from .delta_config import PerfConfig
from .layout import SortedSpill
from ..memory_ivf import MemoryIVF
from .tableio import Batch, DeltaRsIO, MemoryIO, TableIO, batch_len, take

INDEX_TABLE_PROPERTIES = {"delta.enableDeletionVectors": "false"}
STATE_SCHEMA = {"index_version": "int32", "status": "string", "updated_at": "timestamp", "state": "string"}
LOG_SCHEMA = {"ts": "timestamp", "action": "string", "index_version": "int32", "details": "string"}
CENTROID_SCHEMA = {"cluster_id": "int32", "centroid": "vector", "list_size": "int64"}
CODEC_SCHEMA = {"codec": "string", "perf": "string"}


def _now64() -> np.datetime64:
    return np.datetime64(datetime.now(timezone.utc).replace(tzinfo=None), "us")


class DeltaLakehouseStore(VectorStore):
    def __init__(self, tables_uri: str, source_table: str, id_column: str = "id", vector_column: str = "embedding",
                 metric: str = "cosine", change_mode: str = "cdf", change_column: Optional[str] = None,
                 perf: Optional[PerfConfig] = None, io: Optional[TableIO] = None,
                 storage_options: Optional[Callable[[], dict]] = None, index_tables_uri: Optional[str] = None,
                 index_table_properties: Optional[dict] = None, *,
                 writer_coordinator: Optional[Callable[[str], AbstractContextManager]] = None):
        if change_mode not in ("cdf", "column", "antijoin"):
            raise ValueError("change_mode must be cdf | column | antijoin")
        if change_mode == "column" and not change_column:
            raise ValueError("change_mode='column' needs change_column")
        self.perf = perf or PerfConfig()
        if self.perf.threads:
            configure_threads(self.perf.threads)
        if io is None:
            from .onelake import fabric_storage_options
            io = DeltaRsIO(storage_options or fabric_storage_options, threads=self.perf.threads)
        self.io = io
        if hasattr(self.io, "add_vector_column"):
            self.io.add_vector_column(vector_column)
        self.base = tables_uri.rstrip("/")
        self.ibase = (index_tables_uri or tables_uri).rstrip("/")
        self.name = source_table
        self.src = f"{self.base}/{source_table}"
        self.id_col, self.vec_col = id_column, vector_column
        self.metric = metric
        self.change_mode, self.change_column = change_mode, change_column
        self.table_props = INDEX_TABLE_PROPERTIES if index_table_properties is None else index_table_properties
        self.state_table = f"{self.ibase}/{source_table}_vecstate"
        self.log_table = f"{self.ibase}/{source_table}_veclog"
        self.lock_table = f"{self.ibase}/{source_table}_veclock"
        self._coordinator = writer_coordinator
        self._writer_gate = threading.Lock()
        self._writer = None
        self._centroids: dict = {}
        self._codecs: dict = {}
        self._state_cache: Tuple[float, Optional[IndexState]] = (0.0, None)

    # ------------------------------------------------------------------ names
    def index_table(self, v: int) -> str:
        return f"{self.ibase}/{self.name}_vecindex_v{v}"

    def centroid_table(self, v: int) -> str:
        return f"{self.ibase}/{self.name}_veccentroids_v{v}"

    def codec_table(self, v: int) -> str:
        return f"{self.ibase}/{self.name}_veccodec_v{v}"

    @property
    def code_col(self) -> str:
        return "embedding" if self.perf.vector_codec == "float32" else "code"

    def index_schema(self) -> dict:
        s = {"id": "string", "cluster_id": "int32",
             self.code_col: "vector" if self.perf.vector_codec == "float32" else "binary"}
        if self.perf.rescore:
            s["rescore"] = "binary"
        s["indexed_at"] = "timestamp"
        return s

    # ------------------------------------------------------------------ preparation
    def _truncate_raw(self, raw: np.ndarray) -> np.ndarray:
        t = self.perf.truncate_dimension
        if t and raw.ndim == 2 and raw.shape[1] > t:
            return np.ascontiguousarray(raw[:, :t])
        return raw

    def _prepare_rows(self, b: Batch, truncate: bool = True, *, dim: Optional[int] = None
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (ids kept, prepared vectors, ids dropped as invalid)."""
        ids = np.asarray(b[self.id_col]).astype(str)
        raw = np.asarray(b[self.vec_col])
        if dim is not None and raw.ndim == 1 and raw.dtype == object:
            # Ragged or nullable Arrow lists retain a row slot for every changed ID.
            x = np.full((len(ids), dim), np.nan, np.float32)
            for i, row in enumerate(raw):
                if row is not None:
                    v = np.asarray(row, dtype=np.float32)
                    if v.ndim != 1:
                        continue
                    if truncate and self.perf.truncate_dimension:
                        v = v[:self.perf.truncate_dimension]
                    if v.shape == (dim,):
                        x[i] = v
        else:
            x = np.asarray(raw, dtype=np.float32)
        if x.ndim != 2 or len(x) == 0:
            return ids[:0], np.zeros((0, dim or 0), np.float32), ids
        if truncate:
            x = self._truncate_raw(x)
        if not x.shape[1] or (dim is not None and x.shape[1] != dim):
            return ids[:0], np.zeros((0, dim or 0), np.float32), ids
        keep = np.isfinite(x).all(axis=1)
        if self.metric == "cosine":
            keep &= np.any(x != 0, axis=1)
        x = x[keep]
        if self.metric == "cosine" and len(x):
            x = l2_normalize(x)
        return ids[keep], np.ascontiguousarray(x, np.float32), ids[~keep]

    def _prep_query(self, q: np.ndarray, truncate: bool = True) -> np.ndarray:
        q = np.asarray(q, np.float32).reshape(-1)
        t = self.perf.truncate_dimension
        if truncate and t and q.shape[0] > t:
            q = q[:t]
        if not np.isfinite(q).all() or (self.metric == "cosine" and not np.any(q != 0)):
            raise ValueError("query must be one finite vector (nonzero for cosine)")
        return l2_normalize(q) if self.metric == "cosine" else q

    def _check_codec_metric(self):
        if self.metric != "cosine" and self.perf.vector_codec in ("int8", "binary"):
            raise ValueError("int8 / binary codecs are for cosine (semantic similarity) only; "
                             "use float32, bfloat16 or float16 with euclidean")

    def _src_filters(self, until: Optional[str]):
        f = [(self.vec_col, "not_null", None)]
        if self.change_mode == "cdf":
            return f, (int(until) if until not in (None, "") else None)
        if self.change_mode == "column" and until not in (None, ""):
            f.append((self.change_column, "<=", until))
        return f, None

    # ------------------------------------------------------------------ preflight
    def preflight(self) -> dict:
        """Checks before the first build: table readable, vector column shape, CDF, deletion vectors."""
        rep = {"source": self.src, "backend": backend_info()}
        rep["exists"] = self.io.exists(self.src)
        if not rep["exists"]:
            rep["ok"] = False
            return rep
        feats = self.io.features(self.src)
        props = self.io.properties(self.src)
        rep["features"], rep["properties"] = feats, props
        dv = "deletionVectors" in (feats.get("reader_features", []) + feats.get("writer_features", [])) \
            or str(props.get("delta.enableDeletionVectors", "")).lower() == "true"
        rep["source_deletion_vectors"] = dv
        rep["cdf_enabled"] = str(props.get("delta.enableChangeDataFeed", "")).lower() == "true"
        sample = self.io.read(self.src, [self.id_col, self.vec_col], [(self.vec_col, "not_null", None)], sample=100)
        d = int(np.asarray(sample[self.vec_col]).shape[1]) if batch_len(sample) else 0
        rep["dimension"] = d
        rep["rows"] = self.io.count(self.src)
        warnings = []
        if self.change_mode == "cdf" and not rep["cdf_enabled"]:
            warnings.append("change_mode='cdf' but delta.enableChangeDataFeed is not true on the source: "
                            "ALTER TABLE <source> SET TBLPROPERTIES (delta.enableChangeDataFeed = true), "
                            "or use change_mode='column' / 'antijoin'")
        if dv:
            warnings.append("source table uses deletion vectors: verify delta-rs reads it correctly with "
                            "validation notebook part B, or run `REORG TABLE <source> APPLY (PURGE)` / disable "
                            "deletion vectors. The index tables never use them.")
        t = self.perf.truncate_dimension
        if t and d and t >= d:
            warnings.append(f"truncate_dimension={t} >= source dimension {d}: truncation has no effect")
        rep["warnings"] = warnings
        rep["ok"] = rep["exists"] and d > 0
        return rep

    # ------------------------------------------------------------------ discovery
    def count_source_rows(self) -> int:
        return self.io.count(self.src)

    def capture_watermark(self) -> str:
        if self.change_mode == "cdf":
            return str(self.io.version(self.src))
        if self.change_mode == "column":
            v = self.io.max(self.src, self.change_column)
            if v is None:
                return ""
            if isinstance(v, np.datetime64):
                v = str(v)
            return v.isoformat() if hasattr(v, "isoformat") else str(v)
        return utcnow().isoformat()

    def sample_source(self, n: int, until: Optional[str] = None):
        f, ver = self._src_filters(until)
        b = self.io.read(self.src, [self.id_col, self.vec_col], f, ver, sample=int(n))
        if not batch_len(b):
            return np.zeros(0, dtype=str), np.zeros((0, 0), np.float32)
        return np.asarray(b[self.id_col]).astype(str), self._truncate_raw(np.asarray(b[self.vec_col], np.float32))

    # ------------------------------------------------------------------ build
    def create_version(self, version: int) -> None:
        self.drop_version(version)

    def write_centroids(self, version: int, centroids: np.ndarray) -> None:
        self._require_writer()
        c = np.ascontiguousarray(centroids, np.float32)
        self.io.write(self.centroid_table(version), {"cluster_id": np.arange(len(c), dtype=np.int32), "centroid": c,
                                                     "list_size": np.zeros(len(c), np.int64)},
                      CENTROID_SCHEMA, "overwrite")
        self._centroids[version] = c

    def _codec(self, version: int) -> Codec:
        if version not in self._codecs:
            b = self.io.read(self.codec_table(version), ["codec"])
            self._codecs[version] = Codec.from_json(str(b["codec"][0]))
        return self._codecs[version]

    def _build_codec(self, version: int, until: Optional[str], dim: int) -> Codec:
        name = self.perf.vector_codec
        if name in ("int8", "binary"):
            ids, raw = self.sample_source(self.perf.codec_calibration_rows, until)
            _, cal, _ = self._prepare_rows({self.id_col: ids, self.vec_col: raw}, truncate=False)
            codec = Codec.calibrate(name, cal)
        else:
            codec = Codec(name, dim)
        self.io.write(self.codec_table(version), {"codec": np.array([codec.to_json()], dtype=object),
                                                  "perf": np.array([json.dumps(self.perf.as_dict())], dtype=object)},
                      CODEC_SCHEMA, "overwrite")
        self._codecs[version] = codec
        return codec

    def _encode_rows(self, ids, x, centroids, codec: Codec) -> Batch:
        _, lab = K.assign(x, centroids, self.metric)
        rows = {"id": ids, "cluster_id": lab.astype(np.int32),
                self.code_col: x if self.code_col == "embedding" else codec.encode(x)}
        rc = rescore_codec(self.perf.keep_original, x.shape[1])
        if rc is not None:
            rows["rescore"] = rc.encode(x)
        return rows

    def assign_and_write(self, version: int, centroids: np.ndarray, after: Optional[str], until: Optional[str]) -> int:
        self._require_writer()
        self._check_codec_metric()
        c = np.ascontiguousarray(centroids, np.float32)
        if after is None:
            return self._full_build(version, c, until)
        return self._incremental(version, c, after, until)

    def _full_build(self, version: int, c: np.ndarray, until: Optional[str]) -> int:
        codec = self._build_codec(version, until, c.shape[1])
        f, ver = self._src_filters(until)
        p = self.perf
        now = _now64()
        with SortedSpill(len(c), p.sort_buckets, p.memory_budget_bytes, p.spill_dir) as spill:
            for b in self.io.iter_batches(self.src, [self.id_col, self.vec_col], f, ver, p.batch_rows):
                ids, x, _ = self._prepare_rows(b, dim=c.shape[1])
                if len(x):
                    spill.add(self._encode_rows(ids, x, c, codec))

            def stamped() -> Iterator[Batch]:
                for part in spill.sorted_batches(p.batch_rows):
                    part["indexed_at"] = np.full(batch_len(part), now, dtype="datetime64[us]")
                    yield part
            self.io.write_stream(self.index_table(version), stamped(), self.index_schema(), "overwrite",
                                 configuration=self.table_props or None)
            self._last_build = {"rows": spill.rows, "spilled": spill.spilled, "buckets": spill.B}
            return spill.rows

    # ------------------------------------------------------------------ partial index
    def _latest_changes(self, ch: Batch) -> Tuple[Batch, np.ndarray]:
        """CDF rows -> (latest upsert row per id, ids whose latest change is a delete)."""
        n = batch_len(ch)
        if not n:
            return {}, np.zeros(0, dtype=str)
        kind = np.asarray(ch["_change_type"]).astype(str)
        # rows with a null id cannot be indexed and are ignored
        keep = (kind != "update_preimage") & np.array([i is not None for i in np.asarray(ch[self.id_col])])
        ch = take(ch, keep)
        kind = kind[keep]
        ids = np.asarray(ch[self.id_col]).astype(str)
        commits = np.asarray(ch["_commit_version"], np.int64)
        uniq, inv = np.unique(ids, return_inverse=True)
        newest = np.full(len(uniq), -1, np.int64)
        np.maximum.at(newest, inv, commits)
        # Overwriting the source records a delete and an insert per id in one commit: the insert is
        # what the table now holds. Several new rows for one id in that commit have no order, so the
        # id is reported and treated as deleted: neither a stale nor an arbitrary vector is returned.
        ups = np.flatnonzero((commits == newest[inv]) & (kind != "delete"))
        n_ups = np.bincount(inv[ups], minlength=len(uniq))
        if np.any(n_ups > 1):
            warnings.warn("source ids with several new rows in one commit are left out of search and of the index, for "
                          f"example {uniq[n_ups > 1][:5].tolist()}; write one row per id to include them", RuntimeWarning)
        return take(ch, ups[n_ups[inv[ups]] == 1]), uniq[n_ups != 1]

    def _changes(self, version: int, after: str, until: Optional[str]) -> Tuple[Iterator[Batch], np.ndarray]:
        cols = [self.id_col, self.vec_col]
        if self.change_mode == "cdf":
            start = int(after) + 1
            end = int(until) if until not in (None, "") else self.io.version(self.src)
            if end < start:
                return iter(()), np.zeros(0, dtype=str)
            ups, dels = self._latest_changes(self.io.read_cdf(self.src, start, end, cols))
            return (iter([ups]) if batch_len(ups) else iter(())), dels
        if self.change_mode == "column":
            f = [(self.change_column, ">", after)]
            if until not in (None, ""):
                f.append((self.change_column, "<=", until))
            ver = self.io.version(self.src)
            cleared = self.io.read(self.src, [self.id_col], f + [(self.vec_col, "is_null", None)], ver)
            return (self.io.iter_batches(self.src, cols, f + [(self.vec_col, "not_null", None)], ver,
                                         self.perf.batch_rows), np.asarray(cleared[self.id_col]).astype(str))
        # antijoin: compare id sets
        idx = self.index_table(version)
        have = np.asarray(self.io.read(idx, ["id"])["id"]).astype(str)
        src_ids = np.asarray(self.io.read(self.src, [self.id_col])[self.id_col]).astype(str)
        dels = np.setdiff1d(have, src_ids)

        def new_rows():
            for b in self.io.iter_batches(self.src, cols, [(self.vec_col, "not_null", None)], None, self.perf.batch_rows):
                m = ~np.isin(np.asarray(b[self.id_col]).astype(str), have)
                if m.any():
                    yield take(b, m)
        return new_rows(), dels

    def _active_version_for_write(self) -> int:
        st = self.read_state()
        if st is None:
            raise RuntimeError("no active index; run full_index first")
        return st.index_version

    def _incremental(self, version: int, c: np.ndarray, after: str, until: Optional[str]) -> int:
        codec = self._codec(version)
        idx = self.index_table(version)
        ups, dels = self._changes(version, after, until)
        n = 0
        invalid = []
        now = _now64()
        schema = self.index_schema()
        for b in ups:
            ids, x, bad = self._prepare_rows(b, dim=c.shape[1])
            invalid.extend(bad.tolist())
            if not len(x):
                continue
            rows = self._encode_rows(ids, x, c, codec)
            rows["indexed_at"] = np.full(len(ids), now, dtype="datetime64[us]")
            self.io.merge_upsert(idx, rows, schema, key="id")
            n += len(ids)
        gone = list(dict.fromkeys(list(np.asarray(dels).astype(str)) + invalid))
        if gone:
            self.io.delete_keys(idx, "id", gone)
        return n

    def finalize_layout(self, version: int) -> None:
        self._require_writer()
        c = self.load_centroids(version)
        sizes = self.list_sizes(version, len(c))
        self.io.write(self.centroid_table(version), {"cluster_id": np.arange(len(c), dtype=np.int32), "centroid": c,
                                                     "list_size": sizes.astype(np.int64)}, CENTROID_SCHEMA, "overwrite")

    def compact(self, version: Optional[int] = None, zorder: bool = False) -> dict:
        """After many partial-index runs: merge small files (zorder=True also re-clusters by cluster_id)."""
        owner = None
        if not self._owns_writer():
            owner = uuid.uuid4().hex
            if not self.acquire_lock(owner, "compact", 0):
                raise IndexBusyError("compact: another job holds the fast Delta writer guard")
        try:
            v = version if version is not None else self._active_version_for_write()
            return self.io.compact(self.index_table(v), ["cluster_id"] if zorder else None)
        finally:
            if owner is not None:
                self.release_lock(owner)

    def activate(self, state: IndexState, previous: Optional[IndexState]) -> None:
        self._require_writer()
        state.status = "active"
        state.activated_at = utcnow().isoformat()
        state.extra = dict(state.extra or {})
        state.extra["perf"] = self.perf.as_dict()
        state.extra["kernels"] = backend_info()["backend"]
        state.extra["layout"] = getattr(self, "_last_build", {})
        state.index_table = self.index_table(state.index_version)
        state.centroid_table = self.centroid_table(state.index_version)
        self.write_state(state)

    def set_watermark(self, state: IndexState) -> None:
        self.write_state(state)

    # ------------------------------------------------------------------ coordination
    def acquire_lock(self, owner: str, op: str, ttl_minutes: int) -> bool:
        """Enter a non-expiring external exclusion scope, not a Delta-backed lease.

        The coordinator must not admit another writer until this one exits or is
        known unable to write. An expiring lease alone cannot fence Delta commits.
        """
        if not self._writer_gate.acquire(blocking=False):
            return False
        entered = False
        try:
            if self._coordinator is not None:
                scope = self._coordinator(self.lock_table)
                scope.__enter__()  # must raise IndexBusyError rather than yield if busy
                release = lambda: scope.__exit__(None, None, None)
            elif type(self.io) is MemoryIO:
                lock = self.io.writer_lock(self.lock_table)
                if not lock.acquire(blocking=False):
                    return False
                release = lock.release
            else:
                raise RuntimeError("fast Delta writes require an external writer_coordinator "
                                   "that prevents overlapping writers without TTL takeover")
            self._writer = (owner, threading.current_thread(), release)
            entered = True
            return True
        except IndexBusyError:
            return False
        finally:
            if not entered:
                self._writer_gate.release()

    def _owns_writer(self) -> bool:
        writer = self._writer
        return writer is not None and writer[1] is threading.current_thread()

    def _require_writer(self) -> None:
        if not self._owns_writer():
            raise StaleStateError("fast Delta mutation requires the writer guard")

    def holds_lock(self, owner: str) -> bool:
        return self._owns_writer() and self._writer[0] == owner

    def release_lock(self, owner: str) -> None:
        if not self.holds_lock(owner):
            return
        release = self._writer[2]
        self._writer = None
        try:
            release()
        finally:
            self._writer_gate.release()

    def list_versions(self):
        """Index versions that still have a table, from the state history (and the active one)."""
        if not self.io.exists(self.state_table):
            return []
        vs = np.unique(np.asarray(self.io.read(self.state_table, ["index_version"])["index_version"]).astype(int))
        return [int(v) for v in vs if self.io.exists(self.index_table(int(v)))]

    # ------------------------------------------------------------------ deletes
    def delete_ids(self, ids, purge: bool = False) -> int:
        """Remove ids from every index version. Removed rows stay in old Parquet files until the
        index table is vacuumed; for an erasure request, vacuum it afterwards."""
        self._require_writer()
        ids = list(dict.fromkeys(str(i) for i in ids))
        if not ids:
            return 0
        removed = 0
        for v in self.list_versions():
            uri = self.index_table(v)
            have = np.asarray(self.io.read(uri, ["id"], [("id", "in", ids)])["id"]).astype(str)
            if len(have):
                self.io.delete_keys(uri, "id", sorted(set(have.tolist())))
                removed += len(have)
        return removed

    def reconcile_deletes(self, version: int, purge: bool = False) -> int:
        """Remove index rows whose id is gone from the source, in every version that exists.
        Needed for change_mode="column", which cannot see deletes."""
        self._require_writer()
        src_ids = np.asarray(self.io.read(self.src, [self.id_col])[self.id_col]).astype(str)
        removed = 0
        for v in self.list_versions():
            uri = self.index_table(v)
            gone = np.setdiff1d(np.asarray(self.io.read(uri, ["id"])["id"]).astype(str), src_ids)
            if len(gone):
                self.io.delete_keys(uri, "id", gone.tolist())
                removed += len(gone)
        return removed

    def drop_version(self, version: int) -> None:
        self._require_writer()
        for uri in (self.index_table(version), self.centroid_table(version), self.codec_table(version)):
            if self.io.exists(uri):
                self.io.drop(uri)
        self._centroids.pop(version, None)
        self._codecs.pop(version, None)

    # ------------------------------------------------------------------ state
    def read_state(self) -> Optional[IndexState]:
        if not self.io.exists(self.state_table):
            return None
        b = self.io.read(self.state_table, ["updated_at", "state"], [("status", "=", "active")])
        if not batch_len(b):
            return None
        i = int(np.argmax(np.asarray(b["updated_at"]).astype("datetime64[us]")))
        return IndexState.from_json(str(b["state"][i]))

    def _active_state(self) -> IndexState:
        t, st = self._state_cache
        if st is None or time.time() - t > self.perf.state_cache_seconds:
            st = self.read_state()
            self._state_cache = (time.time(), st)
        if st is None:
            raise RuntimeError("no active index; run full_index first")
        return st

    def write_state(self, state: IndexState) -> None:
        self._require_writer()
        stamp = _now64()
        if self.io.exists(self.state_table):
            latest = self.io.max(self.state_table, "updated_at")
            if latest is not None:
                # Preserve publication order across serialized writers with different clocks.
                stamp = max(stamp, np.datetime64(str(latest).replace("Z", "").replace("+00:00", ""), "us")
                            + np.timedelta64(1, "us"))
        self.io.write(self.state_table, {"index_version": np.array([state.index_version], np.int32),
                                         "status": np.array([state.status], dtype=object),
                                         "updated_at": np.array([stamp]),
                                         "state": np.array([state.to_json()], dtype=object)}, STATE_SCHEMA, "append")
        self._state_cache = (0.0, None)

    def log(self, action: str, version: int, details: dict) -> None:
        self._require_writer()
        self.io.write(self.log_table, {"ts": np.array([_now64()]), "action": np.array([action], dtype=object),
                                       "index_version": np.array([version], np.int32),
                                       "details": np.array([to_json(details)], dtype=object)},
                      LOG_SCHEMA, "append")

    # ------------------------------------------------------------------ health inputs
    def load_centroids(self, version: int) -> np.ndarray:
        if version not in self._centroids:
            b = self.io.read(self.centroid_table(version), ["cluster_id", "centroid"])
            order = np.argsort(np.asarray(b["cluster_id"]))
            self._centroids[version] = np.ascontiguousarray(np.asarray(b["centroid"], np.float32)[order])
        return self._centroids[version]

    def list_sizes(self, version: int, nlist: Optional[int]) -> np.ndarray:
        vc = self.io.value_counts(self.index_table(version), "cluster_id")
        k = max(int(nlist or 0), len(self.load_centroids(version)), (max(vc) + 1) if vc else 0)
        sizes = np.zeros(k, np.int64)
        for c, n in vc.items():
            sizes[c] = n
        return sizes

    def _decode_rows(self, version: int, b: Batch) -> np.ndarray:
        if "rescore" in b and batch_len(b):
            rc = rescore_codec(self.perf.keep_original, self._codec(version).dim)
            x = rc.decode(b["rescore"])
        elif self.code_col == "embedding":
            x = np.asarray(b["embedding"], np.float32)
        else:
            x = self._codec(version).decode(b["code"])
        if self.metric == "cosine" and len(x):
            x = K.l2_normalize(x)
        return x

    def _read_cols(self) -> list:
        return ["id", self.code_col] + (["rescore"] if self.perf.rescore else [])

    def sample_index(self, version: int, n: int, since: Optional[str] = None):
        f = [("indexed_at", ">", since)] if since else []
        b = self.io.read(self.index_table(version), self._read_cols() + ["cluster_id"], f, sample=int(n), seed=3)
        if not batch_len(b):
            return np.zeros((0, 0), np.float32), np.zeros(0, np.int64)
        return self._decode_rows(version, b), np.asarray(b["cluster_id"], np.int64)

    def sample_recent_source(self, since: str, n: int) -> np.ndarray:
        st = self.read_state()
        if st is None:
            return np.zeros((0, 0), np.float32)
        x, _ = self.sample_index(st.index_version, n, since=since)
        return x

    # ------------------------------------------------------------------ search
    def _rank(self, version: int, q: np.ndarray, b: Batch, k: int):
        import pandas as pd
        n = batch_len(b)
        if not n:
            return pd.DataFrame({"id": [], "score": []})
        codec = self._codec(version)
        if self.metric == "cosine":
            codes = b[self.code_col]
            codes = np.ascontiguousarray(codes, np.float32).view(np.uint8) if self.code_col == "embedding" else codes
            s = codec.score(codec.prepare_query(q), codes)
        else:
            x = self._decode_rows(version, {self.code_col: b[self.code_col]})
            s = -((x - q) ** 2).sum(1)
        m = min(n, max(k, int(math.ceil(k * self.perf.oversampling))))
        cand = np.argpartition(-s, m - 1)[:m] if m < n else np.arange(n)
        sc = s[cand]
        if "rescore" in b:
            x = rescore_codec(self.perf.keep_original, codec.dim).decode(b["rescore"][cand])
            sc = x @ q if self.metric == "cosine" else -((x - q) ** 2).sum(1)
        top = np.argsort(-sc, kind="stable")[:k]
        return pd.DataFrame({"id": np.asarray(b["id"]).astype(str)[cand[top]], "score": sc[top].astype(np.float32)})

    def _exact_rows(self, q: np.ndarray, b: Batch, k: int, truncate: bool = True):
        import pandas as pd
        ids, x, _ = self._prepare_rows(b, truncate=truncate, dim=len(q))
        if not len(x):
            return pd.DataFrame({"id": [], "score": []})
        s = K.score_f32(q, x) if self.metric == "cosine" else -((x - q) ** 2).sum(1)
        top = np.argsort(-s, kind="stable")[:k]
        return pd.DataFrame({"id": ids[top], "score": s[top].astype(np.float32)})

    def _tail(self, st: IndexState):
        """Return current tail vectors and every ID changed after the watermark."""
        cols = [self.id_col, self.vec_col]
        if self.change_mode == "cdf":
            cur = self.io.version(self.src)
            if cur <= int(st.watermark):
                return None, set()
            ups, dels = self._latest_changes(self.io.read_cdf(self.src, int(st.watermark) + 1, cur, cols))
            changed = set(dels.tolist())
            if batch_len(ups):
                changed.update(np.asarray(ups[self.id_col]).astype(str))
            return ups, changed
        if self.change_mode == "column" and st.watermark:
            f = [(self.change_column, ">", st.watermark)]
            version = self.io.version(self.src)
            changed = self.io.read(self.src, [self.id_col], f, version)
            return self.io.read(self.src, cols, f + [(self.vec_col, "not_null", None)], version), set(
                np.asarray(changed[self.id_col]).astype(str))
        return None, set()

    def search(self, query: np.ndarray, k: int = 10, nprobe: Optional[int] = None, include_tail: bool = True):
        import pandas as pd
        st = self._active_state()
        q = self._prep_query(query)
        c = self.load_centroids(st.index_version)
        p = min(int(nprobe or st.nprobe), len(c))
        key = c @ q if self.metric == "cosine" else -((c - q) ** 2).sum(1)
        probes = [int(i) for i in np.argsort(-key, kind="stable")[:p]]
        b = self.io.read(self.index_table(st.index_version), self._read_cols(), [("cluster_id", "in", probes)])
        tail, changed = self._tail(st) if include_tail else (None, set())
        if changed and batch_len(b):
            b = take(b, ~np.isin(np.asarray(b["id"]).astype(str), list(changed)))
        hits = self._rank(st.index_version, q, b, k)
        hits["source"] = "index"
        if tail is not None and batch_len(tail):
            t = self._exact_rows(q, tail, k)
            t["source"] = "unindexed"
            hits = pd.concat([hits, t])
        return hits.sort_values("score", ascending=False, kind="stable").head(k).reset_index(drop=True)

    def search_exact(self, query: np.ndarray, k: int = 10):
        """Brute force over the source table with the ORIGINAL full-dimension vectors (ground truth)."""
        import pandas as pd
        q = self._prep_query(query, truncate=False)
        best = pd.DataFrame({"id": [], "score": []})
        for b in self.io.iter_batches(self.src, [self.id_col, self.vec_col], [(self.vec_col, "not_null", None)],
                                      None, self.perf.batch_rows):
            part = self._exact_rows(q, b, k, truncate=False)
            best = pd.concat([best, part]).sort_values("score", ascending=False, kind="stable").head(k)
        return best.reset_index(drop=True)

    # ------------------------------------------------------------------ in-memory mode
    def load_in_memory(self, load_rescore: bool = True) -> MemoryIVF:
        """Load the active index (compressed) into notebook memory: .search(queries, k, nprobe) -> (scores, ids)."""
        st = self._active_state()
        cols = ["id", "cluster_id", self.code_col] + (["rescore"] if self.perf.rescore and load_rescore else [])
        b = self.io.read(self.index_table(st.index_version), cols)
        codec = self._codec(st.index_version)
        codes = b[self.code_col]
        if self.code_col == "embedding":
            codes = np.ascontiguousarray(codes, np.float32).view(np.uint8)
        rs = b.get("rescore")
        return MemoryIVF(self.load_centroids(st.index_version), np.asarray(b["id"]).astype(str), b["cluster_id"],
                         codes, codec, rs, rescore_codec(self.perf.keep_original, codec.dim) if rs is not None else None,
                         self.metric, st.nprobe, self.perf.oversampling if rs is not None else 1.0)
