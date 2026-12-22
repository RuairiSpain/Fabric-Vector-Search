"""Table I/O without Spark: a tiny interface the store talks to, with two implementations.

DeltaRsIO   delta-rs (`deltalake`) for metadata, writes, MERGE, DELETE and Change Data Feed;
            DuckDB over the table's Arrow dataset for filtered / sampled / streamed reads.
            Both are preinstalled in Fabric Python notebooks.
MemoryIO    an in-process fake with the same behaviour (versions, CDF, merge), used by the
            unit tests so the store logic is tested without OneLake.

A "batch" is a dict of column name -> NumPy array. Vector columns are 2-D float32
matrices; binary columns are 2-D uint8 matrices (fixed width per row). Converting Arrow
list<float> to a matrix reuses Arrow's flat value buffer (no per-row Python objects).

Column types used in schemas: string, int32, int64, float64, timestamp, vector, binary.
Filters: list of (column, op, value) with op in  =  <=  >  in  not_null  is_null.
"""
from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

Batch = Dict[str, np.ndarray]
Filter = Tuple[str, str, object]


def batch_len(b: Batch) -> int:
    for v in b.values():
        return len(v)
    return 0


def take(b: Batch, idx) -> Batch:
    return {k: v[idx] for k, v in b.items()}


def concat(batches: Sequence[Batch]) -> Batch:
    batches = [b for b in batches if batch_len(b)]
    if not batches:
        return {}
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


class TableIO:
    """Interface. All `uri`s are full table paths (abfss://... or a local folder)."""

    def exists(self, uri: str) -> bool: raise NotImplementedError
    def version(self, uri: str) -> int: raise NotImplementedError
    def properties(self, uri: str) -> dict: raise NotImplementedError
    def features(self, uri: str) -> dict: raise NotImplementedError
    def count(self, uri: str, filters: Sequence[Filter] = (), version: Optional[int] = None) -> int: raise NotImplementedError
    def max(self, uri: str, column: str): raise NotImplementedError
    def value_counts(self, uri: str, column: str) -> Dict[int, int]: raise NotImplementedError
    def read(self, uri: str, columns: Sequence[str], filters: Sequence[Filter] = (), version: Optional[int] = None,
             sample: Optional[int] = None, seed: int = 17) -> Batch: raise NotImplementedError
    def iter_batches(self, uri: str, columns: Sequence[str], filters: Sequence[Filter] = (),
                     version: Optional[int] = None, batch_rows: int = 100_000) -> Iterator[Batch]: raise NotImplementedError
    def read_cdf(self, uri: str, start: int, end: int, columns: Sequence[str]) -> Batch: raise NotImplementedError
    def write(self, uri: str, batch: Batch, schema: Dict[str, str], mode: str = "append",
              configuration: Optional[dict] = None) -> None: raise NotImplementedError
    def write_stream(self, uri: str, batches: Iterable[Batch], schema: Dict[str, str], mode: str = "overwrite",
                     configuration: Optional[dict] = None) -> None: raise NotImplementedError
    def merge_upsert(self, uri: str, batch: Batch, schema: Dict[str, str], key: str) -> None: raise NotImplementedError
    def delete_keys(self, uri: str, key: str, values: Sequence) -> None: raise NotImplementedError
    def compact(self, uri: str, zorder: Optional[Sequence[str]] = None) -> dict: raise NotImplementedError
    def drop(self, uri: str) -> None: raise NotImplementedError


# ============================================================================ helpers (Arrow)

def _sql_ident(c: str) -> str:
    return '"' + c.replace('"', '""') + '"'


def _sql_value(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return repr(float(v)) if isinstance(v, (float, np.floating)) else str(int(v))
    if isinstance(v, datetime):
        v = v.isoformat()
    return "'" + str(v).replace("'", "''") + "'"


def sql_where(filters: Sequence[Filter]) -> str:
    parts = []
    for col, op, val in filters:
        c = _sql_ident(col)
        if op == "not_null":
            parts.append(f"{c} IS NOT NULL")
        elif op == "is_null":
            parts.append(f"{c} IS NULL")
        elif op == "in":
            vals = list(val)
            parts.append(f"{c} IN ({', '.join(_sql_value(v) for v in vals)})" if vals else "FALSE")
        elif op in ("=", "<=", ">", ">=", "<"):
            parts.append(f"{c} {op} {_sql_value(val)}")
        else:
            raise ValueError(f"unsupported filter op {op!r}")
    return (" WHERE " + " AND ".join(parts)) if parts else ""


def arrow_to_batch(table, vector_columns: Sequence[str] = (), binary_columns: Sequence[str] = ()) -> Batch:
    """pyarrow.Table -> Batch. Vector columns -> (n, d) float32; binary -> (n, w) uint8."""
    import pyarrow as pa
    out: Batch = {}
    for name in table.column_names:
        col = table.column(name)
        arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
        if name in vector_columns:
            var_list = pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type)
            widths = np.diff(np.asarray(arr.offsets)) if var_list else np.empty(0)
            ragged = len(widths) > 0 and np.any(widths != widths[0])
            if (var_list or pa.types.is_fixed_size_list(arr.type)) and (arr.null_count or ragged):
                out[name] = np.empty(len(arr), dtype=object)
                out[name][:] = arr.to_pylist()
            else:
                out[name] = list_to_matrix(arr, name)
        elif name in binary_columns:
            out[name] = binary_to_matrix(arr, name)
        elif pa.types.is_timestamp(arr.type):
            out[name] = arr.cast(pa.timestamp("us", tz=arr.type.tz)).to_numpy(zero_copy_only=False).astype("datetime64[us]")
        else:
            out[name] = arr.to_numpy(zero_copy_only=False)
    return out


def list_to_matrix(arr, name: str = "vector") -> np.ndarray:
    """Arrow list<float|double> / fixed_size_list -> (n, d) float32 using the flat value buffer."""
    import pyarrow as pa
    n = len(arr)
    if n == 0:
        return np.zeros((0, 0), np.float32)
    if arr.null_count:
        raise ValueError(f"{name}: {arr.null_count} null vectors (filter them out first)")
    if pa.types.is_fixed_size_list(arr.type):
        d = arr.type.list_size
    else:
        offs = np.asarray(arr.offsets)
        lens = np.diff(offs)
        d = int(lens[0])
        if (lens != d).any():
            bad = int((lens != d).sum())
            raise ValueError(f"{name}: {bad} rows have a different dimension than {d}")
    flat = arr.flatten().to_numpy(zero_copy_only=False)
    return np.ascontiguousarray(flat, dtype=np.float32).reshape(n, d)


def binary_to_matrix(arr, name: str = "code") -> np.ndarray:
    """Arrow binary / large_binary with equal-length values -> (n, w) uint8 without per-row copies."""
    import pyarrow as pa
    n = len(arr)
    if n == 0:
        return np.zeros((0, 0), np.uint8)
    if pa.types.is_fixed_size_binary(arr.type):
        w = arr.type.byte_width
        data = np.frombuffer(arr.buffers()[1], dtype=np.uint8)
        return data[arr.offset * w:(arr.offset + n) * w].reshape(n, w)
    odt = np.int64 if pa.types.is_large_binary(arr.type) else np.int32
    offs = np.frombuffer(arr.buffers()[1], dtype=odt)[arr.offset:arr.offset + n + 1]
    lens = np.diff(offs)
    w = int(lens[0])
    if (lens != w).any():
        raise ValueError(f"{name}: codes have different lengths")
    data = np.frombuffer(arr.buffers()[2], dtype=np.uint8)
    return data[offs[0]:offs[-1]].reshape(n, w)


def batch_to_arrow(batch: Batch, schema: Dict[str, str]):
    """Batch -> pyarrow.Table with Delta-compatible types (vector -> list<float>, binary -> binary)."""
    import pyarrow as pa
    n = batch_len(batch)
    cols, fields = [], []
    for name, typ in schema.items():
        v = batch[name]
        if typ == "vector":
            m = np.ascontiguousarray(v, dtype=np.float32)
            d = m.shape[1] if m.ndim == 2 else 0
            if n * d >= 2 ** 31:
                raise ValueError("batch too large for 32-bit list offsets; lower batch_rows")
            a = pa.ListArray.from_arrays(pa.array(np.arange(0, n * d + 1, max(d, 1), dtype=np.int32)[:n + 1]),
                                         pa.array(m.reshape(-1)))
            t = pa.list_(pa.float32())
        elif typ == "binary":
            m = np.ascontiguousarray(v, dtype=np.uint8)
            w = m.shape[1] if m.ndim == 2 else 0
            offsets = np.arange(0, n * w + 1, max(w, 1), dtype=np.int32)[:n + 1] if w else np.zeros(n + 1, np.int32)
            a = pa.Array.from_buffers(pa.binary(), n, [None, pa.py_buffer(offsets), pa.py_buffer(m.reshape(-1))])
            t = pa.binary()
        elif typ == "string":
            a, t = pa.array(np.asarray(v).astype(str), type=pa.string()), pa.string()
        elif typ == "timestamp":
            t = pa.timestamp("us", tz="UTC")
            a = pa.array(np.asarray(v).astype("datetime64[us]"), type=pa.timestamp("us")).cast(t)
        else:
            t = {"int32": pa.int32(), "int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_()}[typ]
            a = pa.array(np.asarray(v), type=t)
        cols.append(a)
        fields.append(pa.field(name, t, nullable=True))
    return pa.Table.from_arrays(cols, schema=pa.schema(fields))


def arrow_schema(schema: Dict[str, str]):
    import pyarrow as pa
    m = {"vector": pa.list_(pa.float32()), "binary": pa.binary(), "string": pa.string(),
         "timestamp": pa.timestamp("us", tz="UTC"), "int32": pa.int32(), "int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_()}
    return pa.schema([pa.field(k, m[v], nullable=True) for k, v in schema.items()])


def _fetch_arrow(rel):
    """DuckDB relation -> pyarrow.Table across DuckDB versions."""
    for meth in ("to_arrow_table", "fetch_arrow_table", "arrow"):
        if hasattr(rel, meth):
            out = getattr(rel, meth)()
            return out.read_all() if hasattr(out, "read_all") else out
    raise RuntimeError("this DuckDB version cannot return Arrow tables")


def _chunks(batches: Iterable[Batch], max_bytes: int) -> Iterator[Batch]:
    """Join consecutive batches, in order, into batches of about max_bytes."""
    parts, size = [], 0
    for b in batches:
        if not batch_len(b):
            continue
        n = sum(np.asarray(v).nbytes for v in b.values())
        if parts and size + n > max_bytes:
            yield concat(parts)
            parts, size = [], 0
        parts.append(b)
        size += n
    if parts:
        yield concat(parts)


# ============================================================================ delta-rs implementation

class DeltaRsIO(TableIO):
    """delta-rs + DuckDB. `storage_options` is called before every table open, so OneLake
    tokens are refreshed during long builds (notebookutils caches and renews them)."""

    def __init__(self, storage_options: Optional[Callable[[], dict]] = None, threads: Optional[int] = None,
                 vector_columns: Sequence[str] = (), binary_columns: Sequence[str] = ("code", "rescore"),
                 remover: Optional[Callable[[str], None]] = None, write_chunk_bytes: int = 256 * 1024 ** 2):
        self.write_chunk_bytes = int(write_chunk_bytes)
        self._so = storage_options or (lambda: None)
        self.threads = threads
        self.vector_columns = set(vector_columns) | {"embedding", "centroid"}
        self.binary_columns = set(binary_columns)
        self._remover = remover

    def add_vector_column(self, name: str) -> None:
        self.vector_columns.add(name)

    # -- plumbing
    def _dt(self, uri: str, version: Optional[int] = None):
        from deltalake import DeltaTable
        return DeltaTable(uri, version=version, storage_options=self._so())

    def _con(self):
        import duckdb
        con = duckdb.connect()
        if self.threads:
            con.execute(f"SET threads = {int(self.threads)}")
        return con

    def _rel(self, uri, columns, filters, version, sample=None, seed=17, tail=""):
        con = self._con()
        con.register("t", self._dt(uri, version).to_pyarrow_dataset())
        cols = ", ".join(_sql_ident(c) for c in columns) if columns else "*"
        samp = f" USING SAMPLE reservoir({int(sample)} ROWS) REPEATABLE ({int(seed)})" if sample else ""
        return con, con.sql(f"SELECT {cols} FROM t{sql_where(filters)}{samp}{tail}")

    def _to_batch(self, table) -> Batch:
        return arrow_to_batch(table, [c for c in table.column_names if c in self.vector_columns],
                              [c for c in table.column_names if c in self.binary_columns])

    # -- metadata
    def exists(self, uri):
        from deltalake import DeltaTable
        try:
            return bool(DeltaTable.is_deltatable(uri, storage_options=self._so()))
        except AttributeError:      # very old deltalake
            try:
                self._dt(uri)
                return True
            except Exception:
                return False

    def version(self, uri):
        return int(self._dt(uri).version())

    def properties(self, uri):
        return dict(self._dt(uri).metadata().configuration or {})

    def features(self, uri):
        p = self._dt(uri).protocol()
        return {"min_reader_version": p.min_reader_version, "min_writer_version": p.min_writer_version,
                "reader_features": list(p.reader_features or []), "writer_features": list(p.writer_features or [])}

    def count(self, uri, filters=(), version=None):
        con, rel = self._rel(uri, None, filters, version, tail="")
        return int(con.sql(f"SELECT count(*) FROM t{sql_where(filters)}").fetchall()[0][0])

    def max(self, uri, column):
        con, _ = self._rel(uri, [column], (), None)
        v = con.sql(f"SELECT max({_sql_ident(column)}) FROM t").fetchall()[0][0]
        return v

    def value_counts(self, uri, column):
        con, _ = self._rel(uri, [column], (), None)
        rows = con.sql(f"SELECT {_sql_ident(column)}, count(*) FROM t GROUP BY 1").fetchall()
        return {int(k): int(v) for k, v in rows if k is not None}

    # -- reads
    def read(self, uri, columns, filters=(), version=None, sample=None, seed=17):
        _, rel = self._rel(uri, columns, filters, version, sample, seed)
        return self._to_batch(_fetch_arrow(rel))

    def iter_batches(self, uri, columns, filters=(), version=None, batch_rows=100_000):
        _, rel = self._rel(uri, columns, filters, version)
        reader = rel.fetch_record_batch(int(batch_rows))
        import pyarrow as pa
        for rb in reader:
            if rb.num_rows:
                yield self._to_batch(pa.Table.from_batches([rb]))

    def read_cdf(self, uri, start, end, columns):
        import pyarrow as pa
        r = self._dt(uri).load_cdf(starting_version=int(start), ending_version=int(end))
        if not isinstance(r, (pa.RecordBatchReader, pa.Table)):
            r = pa.RecordBatchReader.from_stream(r)        # deltalake 1.x returns an arro3 reader
        tbl = r.read_all() if isinstance(r, pa.RecordBatchReader) else r
        keep = list(columns) + ["_change_type", "_commit_version"]
        return self._to_batch(tbl.select(keep))

    # -- writes
    def write(self, uri, batch, schema, mode="append", configuration=None):
        from deltalake import write_deltalake
        kw = {"schema_mode": "overwrite"} if mode == "overwrite" else {}
        write_deltalake(uri, batch_to_arrow(batch, schema), mode=mode, configuration=configuration,
                        storage_options=self._so(), **kw)

    def write_stream(self, uri, batches, schema, mode="overwrite", configuration=None):
        """Write the stream in order, one Delta commit per chunk of about write_chunk_bytes.

        A stream sorted by cluster_id gives sorted files with tight cluster_id min/max statistics.
        delta-rs (seen from 1.4) hands the record batches of one write to parallel writers, which
        interleaves them, so each chunk is passed as a single record batch. The commits are not
        atomic together: only write to a table that no reader uses yet (an index version before
        activation)."""
        from deltalake import write_deltalake
        first = True
        for chunk in _chunks(batches, self.write_chunk_bytes):
            kw = {"schema_mode": "overwrite"} if first and mode == "overwrite" else {}
            write_deltalake(uri, batch_to_arrow(chunk, schema).combine_chunks(), mode=mode if first else "append",
                            configuration=configuration if first else None, storage_options=self._so(), **kw)
            first = False
        if first:                                   # no rows: still create (or empty) the table
            kw = {"schema_mode": "overwrite"} if mode == "overwrite" else {}
            write_deltalake(uri, arrow_schema(schema).empty_table(), mode=mode, configuration=configuration,
                            storage_options=self._so(), **kw)

    def merge_upsert(self, uri, batch, schema, key):
        if not batch_len(batch):
            return
        (self._dt(uri).merge(source=batch_to_arrow(batch, schema), predicate=f"t.{key} = s.{key}",
                             source_alias="s", target_alias="t")
         .when_matched_update_all().when_not_matched_insert_all().execute())

    def delete_keys(self, uri, key, values):
        values = list(values)
        dt = self._dt(uri)
        for i in range(0, len(values), 1000):
            dt.delete(f"{_sql_ident(key)} IN ({', '.join(_sql_value(v) for v in values[i:i + 1000])})")

    def compact(self, uri, zorder=None):
        dt = self._dt(uri)
        return dt.optimize.z_order(list(zorder)) if zorder else dt.optimize.compact()

    def drop(self, uri):
        if self._remover:
            return self._remover(uri)
        if "://" not in uri:
            shutil.rmtree(uri, ignore_errors=True)
            return
        try:
            import notebookutils  # type: ignore  # Fabric
            if notebookutils.fs.exists(uri):
                notebookutils.fs.rm(uri, True)
        except ImportError as e:   # pragma: no cover
            raise RuntimeError("drop() of a remote table needs notebookutils (Fabric) or a remover=") from e


# ============================================================================ in-memory fake (tests)

@dataclass
class _MemTable:
    schema: Dict[str, str]
    versions: List[Batch] = field(default_factory=list)
    changes: List[Batch] = field(default_factory=list)     # per version: rows + _change_type
    configuration: dict = field(default_factory=dict)


def _mask(b: Batch, filters: Sequence[Filter]) -> np.ndarray:
    n = batch_len(b)
    m = np.ones(n, dtype=bool)
    for col, op, val in filters:
        v = b[col]
        if op in ("not_null", "is_null"):
            valid = np.array([x is not None for x in v], dtype=bool) if v.dtype == object else np.ones(n, bool)
            m &= valid if op == "not_null" else ~valid
            continue
        if np.issubdtype(v.dtype, np.datetime64) and not isinstance(val, (list, tuple, set)):
            val = np.datetime64(str(val).replace("+00:00", "").replace("Z", ""), "us")
        elif isinstance(val, str) and v.dtype.kind in "iuf":      # watermarks are stored as text
            val = np.asarray(val).astype(v.dtype)
        if op == "in":
            m &= np.isin(v, np.asarray(list(val), dtype=v.dtype if v.dtype != object else object))
        elif op == "=":
            m &= v == val
        elif op == "<=":
            m &= v <= val
        elif op == "<":
            m &= v < val
        elif op == ">":
            m &= v > val
        elif op == ">=":
            m &= v >= val
        else:
            raise ValueError(op)
    return m


class MemoryIO(TableIO):
    """Delta-like tables in memory. Every write creates a version and records CDF rows."""

    def __init__(self):
        self.tables: Dict[str, _MemTable] = {}
        self._writer_locks: Dict[str, threading.Lock] = {}
        self._writer_locks_gate = threading.Lock()

    def writer_lock(self, key: str):
        with self._writer_locks_gate:
            return self._writer_locks.setdefault(key, threading.Lock())

    def _t(self, uri) -> _MemTable:
        if uri not in self.tables:
            raise FileNotFoundError(uri)
        return self.tables[uri]

    def _snap(self, uri, version=None) -> Batch:
        t = self._t(uri)
        return t.versions[-1 if version is None else int(version)]

    def exists(self, uri):
        return uri in self.tables

    def version(self, uri):
        return len(self._t(uri).versions) - 1

    def properties(self, uri):
        return dict(self._t(uri).configuration)

    def features(self, uri):
        return {"min_reader_version": 1, "min_writer_version": 2, "reader_features": [], "writer_features": []}

    def count(self, uri, filters=(), version=None):
        return int(_mask(self._snap(uri, version), filters).sum())

    def max(self, uri, column):
        v = self._snap(uri)[column]
        return v.max() if len(v) else None

    def value_counts(self, uri, column):
        u, c = np.unique(self._snap(uri)[column], return_counts=True)
        return {int(a): int(b) for a, b in zip(u, c)}

    def read(self, uri, columns, filters=(), version=None, sample=None, seed=17):
        b = self._snap(uri, version)
        idx = np.flatnonzero(_mask(b, filters))
        if sample is not None and len(idx) > sample:
            idx = np.sort(np.random.default_rng(seed).choice(idx, int(sample), replace=False))
        return {c: b[c][idx] for c in columns}

    def iter_batches(self, uri, columns, filters=(), version=None, batch_rows=100_000):
        b = self.read(uri, columns, filters, version)
        n = batch_len(b)
        for i in range(0, n, batch_rows):
            yield {k: v[i:i + batch_rows] for k, v in b.items()}

    def read_cdf(self, uri, start, end, columns):
        t = self._t(uri)
        parts = []
        for v in range(int(start), int(end) + 1):
            if v < len(t.changes) and batch_len(t.changes[v]):
                ch = t.changes[v]
                parts.append({**{c: ch[c] for c in columns}, "_change_type": ch["_change_type"],
                              "_commit_version": np.full(batch_len(ch), v, dtype=np.int64)})
        return concat(parts) or {**{c: np.zeros(0) for c in columns}, "_change_type": np.zeros(0, object),
                                 "_commit_version": np.zeros(0, np.int64)}

    def _commit(self, uri, snap: Batch, change: Batch):
        t = self._t(uri)
        t.versions.append(snap)
        t.changes.append(change)

    @staticmethod
    def _norm(batch: Batch, schema: Dict[str, str]) -> Batch:
        out = {}
        for c, typ in schema.items():
            v = np.asarray(batch[c])
            if typ == "string":
                v = v.astype(str).astype(object)
            elif typ == "timestamp":
                v = v.astype("datetime64[us]")
            elif typ in ("int32", "int64", "float64"):
                v = v.astype(typ)
            elif typ == "bool":
                v = v.astype(bool)
            elif typ == "vector":
                v = np.ascontiguousarray(v, dtype=np.float32)
            elif typ == "binary":
                v = np.ascontiguousarray(v, dtype=np.uint8)
            out[c] = v
        return out

    def _with_type(self, b: Batch, kind: str) -> Batch:
        return {**b, "_change_type": np.full(batch_len(b), kind, dtype=object)}

    def write(self, uri, batch, schema, mode="append", configuration=None):
        b = self._norm(batch, schema)
        if uri not in self.tables or mode == "overwrite":
            self.tables[uri] = _MemTable(dict(schema), configuration=dict(configuration or {}))
            self._commit(uri, b, self._with_type(b, "insert"))
            return
        cur = self._snap(uri)
        self._commit(uri, concat([cur, b]) if batch_len(cur) else b, self._with_type(b, "insert"))

    def write_stream(self, uri, batches, schema, mode="overwrite", configuration=None):
        parts = [self._norm(b, schema) for b in batches if batch_len(b)]
        self.write(uri, concat(parts) if parts else {c: np.zeros(0) for c in schema}, schema, mode, configuration)

    def merge_upsert(self, uri, batch, schema, key):
        if not batch_len(batch):
            return
        b = self._norm(batch, schema)
        cur = self._snap(uri)
        hit = np.isin(cur[key], b[key])
        kept = take(cur, ~hit)
        updated = np.isin(b[key], cur[key])
        change = concat([self._with_type(take(b, updated), "update_postimage"),
                         self._with_type(take(b, ~updated), "insert")])
        self._commit(uri, concat([kept, b]), change)

    def delete_keys(self, uri, key, values):
        values = list(values)
        if not values:
            return
        cur = self._snap(uri)
        gone = np.isin(cur[key], np.asarray(values, dtype=cur[key].dtype if cur[key].dtype != object else object))
        if gone.any():
            self._commit(uri, take(cur, ~gone), self._with_type(take(cur, gone), "delete"))

    def compact(self, uri, zorder=None):
        return {"numFilesAdded": 0, "numFilesRemoved": 0}

    def drop(self, uri):
        self.tables.pop(uri, None)

    # test helper: plain set of a source table, like an external writer
    def put(self, uri, batch, schema, configuration=None):
        self.write(uri, batch, schema, "append" if uri in self.tables else "overwrite", configuration)
