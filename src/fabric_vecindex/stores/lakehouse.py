"""Lakehouse (Delta) store.

Source table: any Delta table with an id column and an array<float> (or array<double>)
embedding column. It is never modified.

Sidecar tables (same Lakehouse / schema as the source):
    <src>_vecindex_v<N>      id, cluster_id, embedding (unit length for cosine), indexed_at
                             Z-ordered by cluster_id so a cluster filter skips most files
    <src>_veccentroids_v<N>  cluster_id, centroid, list_size
    <src>_vecstate           compatibility/history log; the lease row holds the active pointer
    <src>_veclog             append-only operations / health log
    <src>_veclock            one Delta row for lease and active state (conditional publication)

Change detection for incremental (partial) indexing, in order of preference:
    change_mode="cdf"      Delta Change Data Feed (delta.enableChangeDataFeed = true on the source).
                           Handles inserts, updates and deletes. Watermark = source Delta version.
                           If the versions since the watermark were vacuumed, the manager rebuilds.
    change_mode="column"   a monotonically increasing column (e.g. modified_at / ingest_ts).
                           Inserts and updates only. Watermark = max value indexed. Rows committed
                           late with an older value are picked up by change_lookback_minutes.
    change_mode="antijoin" no change tracking: rows whose id is not yet in the index, and index
                           rows whose id left the source. Works everywhere, costs a join.

Identifiers: table and column names are validated and back-quoted in every SQL statement.
"""
from __future__ import annotations

import json
import re
import time
import uuid
import warnings
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

import numpy as np

from ..state import IndexState, parse_iso, to_json, utcnow
from ..vectors import l2_normalize
from .base import ChangeFeedUnavailable, IndexBusyError, StaleStateError, VectorStore
from .spark_common import assign_dataframe, collect_sample, collect_vectors, to_pandas, score_dataframe

_PART = re.compile(r"^[^\x00-\x1f\x7f`]{1,255}$")
_CDF_GAP = ("VersionNotFound", "DELTA_CHANGE_DATA_FILE_NOT_FOUND", "DELTA_MISSING_CHANGE_DATA",
            "change data was not recorded", "Cannot time travel", "is not available",
            "DELTA_TIMESTAMP_GREATER_THAN_COMMIT", "FileNotFoundException", "DELTA_VERSIONS_NOT_CONTIGUOUS")


def quote_table(name: str) -> str:
    """`catalog`.`schema`.`table` from a dotted name; each part validated (no backticks or control chars)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"invalid table name: {name!r}")
    parts = [p.strip().strip("`") for p in name.split(".")]
    if not 1 <= len(parts) <= 3 or not all(_PART.match(p) for p in parts):
        raise ValueError(f"invalid table name: {name!r}")
    return ".".join(f"`{p}`" for p in parts)


def quote_col(name: str) -> str:
    if not isinstance(name, str) or not _PART.match(name):
        raise ValueError(f"invalid column name: {name!r}")
    return f"`{name}`"


def _is_cdf_gap(e: BaseException) -> bool:
    s = f"{type(e).__name__}: {e}"
    return any(p.lower() in s.lower() for p in _CDF_GAP)


class LakehouseStore(VectorStore):
    def __init__(self, spark, source_table: str, id_column: str = "id", vector_column: str = "embedding",
                 metric: str = "cosine", change_mode: str = "cdf", change_column: Optional[str] = None,
                 layout: str = "zorder", change_lookback_minutes: float = 0.0, state_cache_seconds: float = 30.0,
                 source_version_cache_seconds: float = 0.0):
        """change_lookback_minutes (column mode, timestamp columns): each partial index re-reads rows
        this far behind the watermark, so rows committed late with an older timestamp are not missed
        (MERGE makes the overlap harmless). state_cache_seconds: search re-reads the active state at
        most this often. source_version_cache_seconds: search checks the source table's Delta version
        (one DESCRIBE HISTORY job) at most this often; 0 checks on every search. A value above 0
        means a row committed in that window can be missed by search until the next check.

        Spark jobs per search: the Delta version check (skipped while cached), and one scoring job
        over the probed lists and the unindexed tail together. The change feed read for the tail is
        cached in Spark memory per source version, so repeated searches between commits do not
        re-read the change files."""
        if change_mode not in ("cdf", "column", "antijoin"):
            raise ValueError("change_mode must be cdf | column | antijoin")
        if change_mode == "column" and not change_column:
            raise ValueError("change_mode='column' needs change_column")
        self.spark = spark
        self.src = source_table
        self._src_q = quote_table(source_table)
        self.id_col = id_column
        self.vec_col = vector_column
        self._id_q, self._vec_q = quote_col(id_column), quote_col(vector_column)
        self.metric = metric
        self.change_mode = change_mode
        self.change_column = change_column
        self._chg_q = quote_col(change_column) if change_column else None
        self.layout = layout
        self.lookback = float(change_lookback_minutes or 0.0)
        self.state_cache_seconds = float(state_cache_seconds)
        self.state_table = quote_table(f"{source_table}_vecstate")
        self.log_table = quote_table(f"{source_table}_veclog")
        self.lock_table = quote_table(f"{source_table}_veclock")
        self._centroid_cache = {}
        self._state_cache: Tuple[float, Optional[IndexState]] = (0.0, None)
        self.source_version_cache_seconds = float(source_version_cache_seconds or 0.0)
        self._srcv_cache: Tuple[float, Optional[int]] = (0.0, None)
        self._tail_cache = None   # ((index_version, watermark, source_version), tail_df, changed_df, latest_df)
        self._duplicate_ids: List[str] = []       # examples found by the last _latest_changes

    # ------------------------------------------------------------------ names
    def index_table(self, v: int) -> str:
        return quote_table(f"{self.src}_vecindex_v{int(v)}")

    def centroid_table(self, v: int) -> str:
        return quote_table(f"{self.src}_veccentroids_v{int(v)}")

    def _col(self, name: str):
        from pyspark.sql import functions as F
        return F.col(quote_col(name))

    def _source_df(self):
        return self.spark.table(self._src_q)

    def _source_version(self) -> int:
        return int(self.spark.sql(f"DESCRIBE HISTORY {self._src_q} LIMIT 1").collect()[0]["version"])

    def _cached_source_version(self) -> int:
        t, v = self._srcv_cache
        if v is not None and self.source_version_cache_seconds > 0 \
                and time.monotonic() - t < self.source_version_cache_seconds:
            return v
        v = self._source_version()
        self._srcv_cache = (time.monotonic(), v)
        return v

    # ------------------------------------------------------------------ coordination
    def _ensure_lease_table(self):
        self.spark.sql(f"CREATE TABLE IF NOT EXISTS {self.lock_table} (k string, owner string, op string, "
                       "acquired_at timestamp, expires_at timestamp, released boolean, "
                       "active_state string, publication_id string) USING delta")
        schema = {"active_state": "string", "publication_id": "string"}
        missing = schema.keys() - set(self.spark.table(self.lock_table).columns)
        if missing:
            columns = ", ".join(f"{column} {schema[column]}" for column in sorted(missing))
            try:
                self.spark.sql(f"ALTER TABLE {self.lock_table} ADD COLUMNS ({columns})")
            except Exception:
                if missing - set(self.spark.table(self.lock_table).columns):
                    raise

    def _lease_rows(self, *, live=False):
        frame = self.spark.table(self.lock_table).where("k = 'index'")
        if live:
            frame = frame.where("NOT released AND expires_at > current_timestamp()")
        rows = frame.limit(2).collect()
        if len(rows) > 1:
            raise StaleStateError("Delta lease table contains more than one index row")
        return rows

    def acquire_lock(self, owner: str, op: str, ttl_minutes: int) -> bool:
        """Lease renewal/acquisition and publication contend on the same Delta row."""
        from delta.tables import DeltaTable
        self._ensure_lease_table()
        row = self._lease_rows()
        seed = self._legacy_state() if not row or row[0]["active_state"] is None else None
        now = datetime.now(timezone.utc)
        src = self.spark.createDataFrame(
            [("index", owner, op, now, now + timedelta(minutes=int(ttl_minutes)), False,
              seed.to_json() if seed else None, None)],
            "k string, owner string, op string, acquired_at timestamp, expires_at timestamp, released boolean, "
            "active_state string, publication_id string")
        try:
            updates = {key: f"s.{key}" for key in ("owner", "op", "acquired_at", "expires_at", "released")}
            updates["active_state"] = "coalesce(t.active_state, s.active_state)"
            (DeltaTable.forName(self.spark, self.lock_table).alias("t").merge(src.alias("s"), "t.k = s.k")
             .whenMatchedUpdate(condition="t.released OR t.expires_at <= current_timestamp()", set=updates)
             .whenNotMatchedInsertAll().execute())
        except Exception as e:  # concurrent MERGE on the lease row: the other job won
            if "Concurrent" in type(e).__name__ or "Concurrent" in str(e):
                return False
            raise
        return self.holds_lock(owner)

    def holds_lock(self, owner: str) -> bool:
        row = self._lease_rows(live=True)
        return bool(row) and row[0]["owner"] == owner

    def renew_lock(self, owner: str, op: str, ttl_minutes: int) -> bool:
        from delta.tables import DeltaTable
        from pyspark.sql import functions as F
        DeltaTable.forName(self.spark, self.lock_table).update(
            condition=(F.col("k") == "index") & (F.col("owner") == F.lit(owner)) & ~F.col("released")
            & (F.col("expires_at") > F.current_timestamp()),
            set={"expires_at": F.lit(datetime.now(timezone.utc) + timedelta(minutes=int(ttl_minutes)))})
        return self.holds_lock(owner)

    def release_lock(self, owner: str) -> None:
        from delta.tables import DeltaTable
        from pyspark.sql import functions as F
        DeltaTable.forName(self.spark, self.lock_table).update(
            condition=(F.col("k") == "index") & (F.col("owner") == F.lit(owner)), set={"released": F.lit(True)})

    def list_versions(self) -> List[int]:
        parts = [p.strip().strip("`") for p in self.src.split(".")]
        base, ns = parts[-1], ".".join(f"`{p}`" for p in parts[:-1])
        tables = self.spark.catalog.listTables(ns) if ns else self.spark.catalog.listTables()
        pat = re.compile(re.escape(base) + r"_vecindex_v(\d+)$", re.IGNORECASE)
        return sorted(int(m.group(1)) for t in tables if (m := pat.match(t.name)))

    # ------------------------------------------------------------------ discovery
    def count_source_rows(self) -> int:
        return self._source_df().count()

    def capture_watermark(self) -> str:
        if self.change_mode == "cdf":
            return str(self._source_version())
        if self.change_mode == "column":
            from pyspark.sql import functions as F
            v = self._source_df().agg(F.max(self._col(self.change_column))).collect()[0][0]
            return "" if v is None else (v.isoformat() if hasattr(v, "isoformat") else str(v))
        return utcnow().isoformat()

    def _rows_until(self, until: Optional[str]):
        """Source rows as of the build watermark (time travel for CDF so the build is consistent)."""
        if until and self.change_mode == "cdf":
            return self.spark.read.option("versionAsOf", int(until)).table(self._src_q)
        df = self._source_df()
        if until and self.change_mode == "column":
            df = df.where(self._col(self.change_column) <= until)
        return df

    def sample_source(self, n: int, until: Optional[str] = None):
        df = self._rows_until(until).select(self._col(self.id_col), self._col(self.vec_col)) \
            .where(self._col(self.vec_col).isNotNull())
        total = df.count()
        frac = min(1.0, (n * 1.2) / max(total, 1))
        pdf = to_pandas(df.sample(False, frac, seed=17).limit(n))
        keep, x = collect_sample(pdf, self.vec_col)
        return pdf[self.id_col].astype(str).values[keep], x

    # ------------------------------------------------------------------ build
    def _guard_not_active(self, version: int, what: str) -> None:
        cur = self.read_state()
        if cur is not None and cur.index_version == int(version):
            raise StaleStateError(f"version {version} is the active index; refusing to {what} it")

    def create_version(self, version: int) -> None:
        self._guard_not_active(version, "recreate")
        # Exclusive table creation reserves the number even if the builder crashes before assignment.
        self.spark.sql(f"CREATE TABLE {self.index_table(version)} "
                       "(id string, cluster_id int, embedding array<float>, indexed_at timestamp) USING delta")

    def write_centroids(self, version: int, centroids: np.ndarray) -> None:
        import pandas as pd
        pdf = pd.DataFrame({"cluster_id": np.arange(len(centroids), dtype="int32"),
                            "centroid": [c.astype("float32") for c in centroids],
                            "list_size": np.zeros(len(centroids), dtype="int64")})
        (self.spark.createDataFrame(pdf, "cluster_id int, centroid array<float>, list_size long")
         .write.mode("overwrite").format("delta").saveAsTable(self.centroid_table(version)))
        self._centroid_cache[version] = np.asarray(centroids, dtype="float32")

    def assign_and_write(self, version: int, centroids: np.ndarray, after: Optional[str], until: Optional[str]) -> int:
        if after is None:                                     # full build
            df = self._rows_until(until).where(self._col(self.vec_col).isNotNull())
            out = assign_dataframe(self.spark, df, centroids, self.metric, self.id_col, self.vec_col)
            out.write.mode("overwrite").format("delta").saveAsTable(self.index_table(version))
            return self.spark.table(self.index_table(version)).count()
        try:
            return self._incremental(version, centroids, after, until)
        except ChangeFeedUnavailable:
            raise
        except Exception as e:
            if self.change_mode == "cdf" and _is_cdf_gap(e):
                raise ChangeFeedUnavailable(f"Delta versions after {after} cannot be read: {e}") from e
            raise

    def _lookback(self, after: str) -> str:
        if not self.lookback:
            return after
        try:
            d = parse_iso(after)
        except ValueError:
            return after                          # numeric change column: no lookback
        return (d - timedelta(minutes=self.lookback)).isoformat()

    def _latest_changes(self, start: int, end: int):
        """Newest change per id in a pinned CDF interval.

        Overwriting the source records a delete and an insert per id in one commit: the insert is
        what the table now holds, so it wins. Several new rows for one id in that commit have no
        defined order: the id is reported and treated as deleted, so neither a stale nor an
        arbitrary vector is returned. Rows with a null id cannot be indexed and are ignored."""
        from pyspark.sql import functions as F
        from pyspark.sql.window import Window
        r = (self.spark.read.format("delta").option("readChangeFeed", "true")
             .option("startingVersion", int(start)).option("endingVersion", int(end)))
        key = self._col(self.id_col).cast("string")
        ch = r.table(self._src_q).where((F.col("_change_type") != "update_preimage") & key.isNotNull())
        w = Window.partitionBy(key).orderBy(F.col("_commit_version").desc())
        latest = ch.withColumn("_fvi_latest_rank", F.rank().over(w)).where("_fvi_latest_rank = 1")
        upsert = F.col("_change_type") != "delete"
        latest = latest.withColumn("_fvi_upserts", F.sum(F.when(upsert, 1).otherwise(0)).over(Window.partitionBy(key)))
        dup = F.col("_fvi_upserts") > 1
        self._duplicate_ids = [r["_cid"] for r in latest.where(dup).select(key.alias("_cid")).distinct().take(20)]
        if self._duplicate_ids:
            warnings.warn(f"source ids with several new rows in one commit are left out of search and of the index, "
                          f"for example {self._duplicate_ids[:5]}; write one row per id to include them", RuntimeWarning)
        return (latest.where(upsert | (F.col("_fvi_upserts") == 0))
                .withColumn("_change_type", F.when(dup, F.lit("delete")).otherwise(F.col("_change_type"))))

    def _incremental(self, version: int, centroids: np.ndarray, after: str, until: Optional[str]) -> int:
        from delta.tables import DeltaTable
        from pyspark.sql import functions as F
        idx = self.index_table(version)
        changed = deletes = None
        if self.change_mode == "cdf":
            start = int(after) + 1
            end = int(until) if until else self._source_version()
            if end < start:
                return 0
            latest = self._latest_changes(start, end)
            ups = latest.where(F.col("_change_type") != "delete").select(self._col(self.id_col), self._col(self.vec_col))
            changed = latest.select(self._col(self.id_col).cast("string").alias("id"))
        elif self.change_mode == "column":
            src = self.spark.read.option("versionAsOf", self._source_version()).table(self._src_q)
            ups = src.where(self._col(self.change_column) > self._lookback(after))
            if until:
                ups = ups.where(self._col(self.change_column) <= until)
            changed = ups.select(self._col(self.id_col).cast("string").alias("id"))
            ups = ups.select(self._col(self.id_col), self._col(self.vec_col))
        else:  # antijoin
            src = self._source_df().select(self._col(self.id_col).cast("string").alias("_sid"), self._col(self.vec_col))
            have = self.spark.table(idx).select("id")
            ups = (src.join(have, src["_sid"] == have["id"], "left_anti")
                   .select(F.col("_sid").alias(self.id_col), self._col(self.vec_col)))
            deletes = have.join(src, have["id"] == src["_sid"], "left_anti").select("id")
        assigned = assign_dataframe(self.spark, ups.where(self._col(self.vec_col).isNotNull()), centroids,
                                    self.metric, self.id_col, self.vec_col).cache()
        try:
            n = assigned.count()
            target = DeltaTable.forName(self.spark, idx)
            if n:
                (target.alias("t").merge(assigned.alias("s"), "t.id = s.id")
                 .whenMatchedUpdateAll().whenNotMatchedInsertAll().execute())
            if changed is not None:
                # Assignment drops every non-scoreable vector, not just NULL.
                deletes = changed.join(assigned.select("id"), "id", "left_anti").distinct()
            if deletes is not None:
                target.alias("t").merge(deletes.alias("d"), "t.id = d.id").whenMatchedDelete().execute()
        finally:
            assigned.unpersist()
        if self.change_mode == "cdf" and self._duplicate_ids:
            self.log("duplicate_ids_skipped", version, {"example_ids": self._duplicate_ids})
        return n

    def finalize_layout(self, version: int) -> None:
        if self.layout == "zorder":
            self.spark.sql(f"OPTIMIZE {self.index_table(version)} ZORDER BY (cluster_id)")
        elif self.layout == "optimize":
            self.spark.sql(f"OPTIMIZE {self.index_table(version)}")
        sizes = self.list_sizes(version, None)
        import pandas as pd
        from delta.tables import DeltaTable
        upd = self.spark.createDataFrame(pd.DataFrame({"cluster_id": np.arange(len(sizes), dtype="int32"),
                                                       "list_size": sizes.astype("int64")}))
        (DeltaTable.forName(self.spark, self.centroid_table(version)).alias("c")
         .merge(upd.alias("u"), "c.cluster_id = u.cluster_id")
         .whenMatchedUpdate(set={"list_size": "u.list_size"}).execute())

    def _cas_state(self, state: IndexState, previous: Optional[IndexState], owner: str) -> None:
        """Update active state and validate the fence in one Delta transaction on the lease row."""
        from delta.tables import DeltaTable
        from pyspark.sql import functions as F
        expected = previous.to_json() if previous is not None else None
        publication_id = uuid.uuid4().hex
        try:
            DeltaTable.forName(self.spark, self.lock_table).update(
                condition=(F.col("k") == "index") & (F.col("owner") == F.lit(owner)) & ~F.col("released")
                & (F.col("expires_at") > F.current_timestamp()) & F.col("active_state").eqNullSafe(F.lit(expected)),
                set={"active_state": F.lit(state.to_json()), "publication_id": F.lit(publication_id)})
        except Exception as e:
            if "Concurrent" in type(e).__name__ or "Concurrent" in str(e):
                raise StaleStateError("concurrent Delta publication or lease change") from e
            raise
        rows = self._lease_rows()
        if not rows or rows[0]["publication_id"] != publication_id:
            raise StaleStateError("Delta publication rejected: active state or lease changed")
        self._state_cache = (0.0, None)
        try:
            self._append_state_history(state)
        except Exception as e:
            # The authoritative Delta commit already succeeded.
            warnings.warn(f"active Delta state committed, but its history row could not be appended: {e}",
                          RuntimeWarning)

    def publish_activation(self, state, previous, owner):
        active = IndexState.from_json(state.to_json())
        active.status = "active"
        active.activated_at = utcnow().isoformat()
        self._cas_state(active, previous, owner)
        state.status, state.activated_at = active.status, active.activated_at

    def publish_watermark(self, state, expected, owner):
        if state.index_version != expected.index_version:
            raise StaleStateError("Delta watermark must update the active version")
        self._cas_state(state, expected, owner)

    def _publish_direct(self, publish, state, previous):
        owner = uuid.uuid4().hex
        if not self.acquire_lock(owner, "publish", 240):
            raise IndexBusyError("another job holds the Delta index lease")
        try:
            publish(state, previous, owner)
        finally:
            self.release_lock(owner)

    def activate(self, state: IndexState, previous: Optional[IndexState]) -> None:
        self._publish_direct(self.publish_activation, state, previous)

    def set_watermark(self, state: IndexState) -> None:
        current = self.read_state()
        if current is None or current.index_version != state.index_version:
            raise StaleStateError("cannot update an inactive Delta version")
        self._publish_direct(self.publish_watermark, state, current)

    def drop_version(self, version: int) -> None:
        self._guard_not_active(version, "drop")
        self.spark.sql(f"DROP TABLE IF EXISTS {self.index_table(version)}")
        self.spark.sql(f"DROP TABLE IF EXISTS {self.centroid_table(version)}")

    # ------------------------------------------------------------------ deletes
    def reconcile_deletes(self, version: int, purge: bool = False) -> int:
        """Remove index rows whose id is gone from the source, in every version that exists.
        Needed for change_mode="column" (which cannot see deletes); harmless for the others."""
        from pyspark.sql import functions as F
        src_ids = self._source_df().select(F.col(quote_col(self.id_col)).cast("string").alias("id")).distinct()
        removed = 0
        for v in self.list_versions():
            orphans = self.spark.table(self.index_table(v)).select("id").distinct().join(src_ids, "id", "left_anti")
            removed += self._delete_from(v, orphans)
        return removed

    def delete_ids(self, ids, purge: bool = False) -> int:
        """Remove ids from every index version. Deleted rows stay in old Parquet files until VACUUM
        runs on the index table; for an erasure request, run VACUUM afterwards (purge is not
        available in Delta)."""
        ids = [str(i) for i in ids]
        if not ids:
            return 0
        df = self.spark.createDataFrame([(i,) for i in ids], "id string")
        for v in self.list_versions():
            self._delete_from(v, df)
        return len(ids)

    def _delete_from(self, version: int, ids_df) -> int:
        from delta.tables import DeltaTable
        n = ids_df.count()
        if n:
            (DeltaTable.forName(self.spark, self.index_table(version)).alias("t")
             .merge(ids_df.alias("d"), "t.id = d.id").whenMatchedDelete().execute())
        return int(n)

    # ------------------------------------------------------------------ state
    def _legacy_state(self) -> Optional[IndexState]:
        if not self.spark.catalog.tableExists(self.state_table):
            return None
        rows = (self.spark.table(self.state_table).where("status = 'active'")
                .orderBy("updated_at", ascending=False).limit(1).collect())
        return IndexState.from_json(rows[0]["state"]) if rows else None

    def read_state(self) -> Optional[IndexState]:
        data = None
        if self.spark.catalog.tableExists(self.lock_table):
            if "active_state" in self.spark.table(self.lock_table).columns:
                rows = self._lease_rows()
                if rows:
                    data = rows[0]["active_state"]
        st = IndexState.from_json(data) if data is not None else self._legacy_state()
        self._state_cache = (time.monotonic(), st)
        return st

    def _cached_state(self) -> Optional[IndexState]:
        t, st = self._state_cache
        if st is not None and time.monotonic() - t < self.state_cache_seconds:
            return st
        return self.read_state()

    def write_state(self, state: IndexState) -> None:
        if state.status == "active":
            raise ValueError("publish active Delta state using activate() or set_watermark()")
        self._append_state_history(state)

    def _append_state_history(self, state: IndexState) -> None:
        self.spark.createDataFrame([(state.index_version, state.status, datetime.now(timezone.utc), state.to_json())],
                                   "index_version int, status string, updated_at timestamp, state string") \
            .write.mode("append").format("delta").saveAsTable(self.state_table)
        self._state_cache = (0.0, None)

    def log(self, action: str, version: int, details: dict) -> None:
        self.spark.createDataFrame([(datetime.now(timezone.utc), action, version, to_json(details))],
                                   "ts timestamp, action string, index_version int, details string") \
            .write.mode("append").format("delta").saveAsTable(self.log_table)

    # ------------------------------------------------------------------ health inputs
    def load_centroids(self, version: int) -> np.ndarray:
        if version not in self._centroid_cache:
            pdf = to_pandas(self.spark.table(self.centroid_table(version)).orderBy("cluster_id"))
            self._centroid_cache[version] = collect_vectors(pdf, "centroid")
        return self._centroid_cache[version]

    def list_sizes(self, version: int, nlist: Optional[int]) -> np.ndarray:
        rows = self.spark.table(self.index_table(version)).groupBy("cluster_id").count().collect()
        k = nlist or (max((r["cluster_id"] for r in rows), default=-1) + 1)
        k = max(k, len(self.load_centroids(version)))
        sizes = np.zeros(k, dtype="int64")
        for r in rows:
            sizes[r["cluster_id"]] = r["count"]
        return sizes

    def sample_index(self, version: int, n: int, since: Optional[str] = None):
        from pyspark.sql import functions as F
        df = self.spark.table(self.index_table(version))
        if since:
            df = df.where(F.col("indexed_at") > F.to_timestamp(F.lit(str(since))))
        total = df.count()
        if total == 0:
            return np.zeros((0, 0), "float32"), np.zeros(0, "int64")
        pdf = to_pandas(df.sample(False, min(1.0, n * 1.2 / total), seed=3).limit(n))
        return collect_vectors(pdf), pdf["cluster_id"].values.astype("int64")

    def sample_recent_source(self, since: str, n: int) -> np.ndarray:
        st = self.read_state()
        v = st.index_version if st else None
        if v is None:
            return np.zeros((0, 0), "float32")
        x, _ = self.sample_index(v, n, since=since)
        return x

    # ------------------------------------------------------------------ search
    def _tail(self, state: IndexState):
        """(tail, changed): source rows changed after the watermark, newest version per id and
        without deletes (searched exactly), and the ids of every changed or deleted row (their
        index rows are stale and are skipped). Both are Spark DataFrames, or (None, None)."""
        from pyspark.sql import functions as F
        if self.change_mode == "cdf":
            srcv = self._cached_source_version()
            if srcv <= int(state.watermark):
                self._drop_tail_cache()
                return None, None
            key = (state.index_version, str(state.watermark), srcv)
            if self._tail_cache is not None and self._tail_cache[0] == key:
                return self._tail_cache[1], self._tail_cache[2]
            try:
                latest = self._latest_changes(int(state.watermark) + 1, srcv)
            except Exception as e:
                if _is_cdf_gap(e):
                    raise RuntimeError("changes after the index watermark are no longer readable; run the "
                                       f"partial index (it rebuilds when needed): {e}") from e
                raise
            changed = latest.select(self._col(self.id_col).cast("string").alias("_cid"))
            tail = latest.where((F.col("_change_type") != "delete") & self._col(self.vec_col).isNotNull()).select(
                self._col(self.id_col).cast("string").alias("id"), self._col(self.vec_col).alias("embedding"))
            self._drop_tail_cache()
            try:
                latest.cache()
                self._tail_cache = (key, tail, changed, latest)
            except Exception:  # noqa: BLE001 - caching is an optimisation only
                self._tail_cache = None
            return tail, changed
        if self.change_mode == "column" and state.watermark:
            src = self._source_df()
            ups = src.where(self._col(self.change_column) > state.watermark)
            tail = ups.select(self._col(self.id_col).cast("string").alias("id"), self._col(self.vec_col).alias("embedding"))
            return tail, tail.select(F.col("id").alias("_cid"))
        return None, None

    def _drop_tail_cache(self) -> None:
        if self._tail_cache is not None:
            try:
                self._tail_cache[3].unpersist()
            except Exception:  # noqa: BLE001
                pass
            self._tail_cache = None

    def search_candidates(self, state: IndexState, query: np.ndarray, nprobe: Optional[int] = None,
                          *, include_tail: bool = True, allowed_ids=None):
        """Return (Spark candidate frame, probe count) before ranking; allowed_ids has an id column."""
        from pyspark.sql import functions as F
        nprobe = nprobe or state.nprobe
        q = np.asarray(query, dtype="float32")
        if q.ndim != 1 or not np.isfinite(q).all() or (self.metric == "cosine" and not np.any(q != 0)):
            raise ValueError("query must be one finite vector (nonzero for cosine)")
        if self.metric == "cosine":
            q = l2_normalize(q)
        c = self.load_centroids(state.index_version)
        key = c @ q if self.metric == "cosine" else -((c - q) ** 2).sum(1)
        probes = [int(i) for i in np.argsort(-key, kind="stable")[:max(1, int(nprobe))]]
        idx = self.spark.table(self.index_table(state.index_version)).where(F.col("cluster_id").isin(probes))
        tail = changed = None
        if include_tail:
            tail, changed = self._tail(state)
        if changed is not None:   # changed or deleted after the watermark: the index row is stale
            idx = idx.join(changed, idx["id"] == changed["_cid"], "left_anti")
        # one scoring job: index rows are stored as unit vectors, tail rows are raw source vectors
        cand = idx.select("id", "embedding", F.lit(False).alias("_norm"), F.lit("index").alias("source"))
        if tail is not None:
            cand = cand.unionByName(tail.select("id", "embedding", F.lit(True).alias("_norm"),
                                                F.lit("unindexed").alias("source")))
        if allowed_ids is not None:
            cand = cand.join(allowed_ids, "id", "left_semi")
        return cand, len(probes)

    def search(self, query: np.ndarray, k: int = 10, nprobe: Optional[int] = None, include_tail: bool = True):
        import pandas as pd
        st = self._cached_state()
        if st is None:
            raise RuntimeError("no active index; run full_index first")
        cand, _ = self.search_candidates(st, query, nprobe, include_tail=include_tail)
        fetch = int(k)
        while True:
            hits = score_dataframe(self.spark, cand, query, fetch, self.metric, normalize_col="_norm", keep_col="source")
            exhausted = len(hits) < fetch
            if len(hits) and self.change_mode != "cdf":     # only the change feed shows deletes
                hits = hits[hits["id"].isin(self._existing_ids(hits["id"].unique().tolist()))]
            if exhausted or hits["id"].nunique() >= k:
                break
            fetch *= 4                                       # deleted rows took places in the top k
        if not len(hits):
            return pd.DataFrame(columns=["id", "score", "source"])
        # defensive: changed ids are already removed from the index side by the anti-join
        hits = hits.sort_values(["score"], ascending=False).drop_duplicates("id", keep="first")
        return hits.head(k).reset_index(drop=True)

    def _existing_ids(self, ids) -> set:
        key = self._col(self.id_col).cast("string")
        return {r["id"] for r in self._source_df().where(key.isin(ids)).select(key.alias("id")).distinct().collect()}

    def search_exact(self, query: np.ndarray, k: int = 10):
        df = self._source_df().select(self._col(self.id_col).cast("string").alias("id"),
                                      self._col(self.vec_col).alias("embedding")).where("embedding IS NOT NULL")
        return score_dataframe(self.spark, df, query, k, self.metric, normalize_rows=True)

    # ------------------------------------------------------------------ in-memory mode
    def load_in_memory(self, use_faiss: bool = True):
        """Load the active index into the notebook for millisecond searches.

        Returns an object with .search(queries, k, nprobe) -> (scores, ids).
        Uses a FAISS IndexIVFFlat built on the same centroids when FAISS is installed,
        else the NumPy IVFSearcher. Memory: rows x dim x 4 bytes.
        """
        from ..ivf import IVFSearcher
        st = self.read_state()
        if st is None:
            raise RuntimeError("no active index; run full_index first")
        pdf = to_pandas(self.spark.table(self.index_table(st.index_version)))
        x = collect_vectors(pdf)
        ids = pdf["id"].astype(str).values
        c = self.load_centroids(st.index_version)
        if use_faiss:
            try:
                import faiss
                d = x.shape[1]
                metric = faiss.METRIC_INNER_PRODUCT if self.metric == "cosine" else faiss.METRIC_L2
                quant = faiss.IndexFlatIP(d) if self.metric == "cosine" else faiss.IndexFlatL2(d)
                quant.add(c)
                ivf = faiss.IndexIVFFlat(quant, d, len(c), metric)
                ivf.is_trained = True
                ivf.add_core(len(x), faiss.swig_ptr(x), faiss.swig_ptr(np.arange(len(x), dtype="int64")),
                             faiss.swig_ptr(pdf["cluster_id"].values.astype("int64")))
                return _FaissWrapper(ivf, ids, st.nprobe, self.metric)
            except ImportError:
                pass
        return _NumpyWrapper(IVFSearcher(c, x, pdf["cluster_id"].values, ids, self.metric), st.nprobe, self.metric)


class _FaissWrapper:
    def __init__(self, index, ids, nprobe, metric):
        self.index, self.ids, self.nprobe, self.metric = index, ids, nprobe, metric

    def search(self, queries, k=10, nprobe=None):
        import faiss
        q = np.atleast_2d(np.asarray(queries, dtype="float32"))
        if self.metric == "cosine":
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        self.index.nprobe = nprobe or self.nprobe
        s, i = self.index.search(q, k)
        return s, np.where(i >= 0, self.ids[np.maximum(i, 0)], None)


class _NumpyWrapper:
    def __init__(self, searcher, nprobe, metric):
        self.searcher, self.nprobe, self.metric = searcher, nprobe, metric

    def search(self, queries, k=10, nprobe=None):
        q = np.atleast_2d(np.asarray(queries, dtype="float32"))
        if self.metric == "cosine":
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        s, ids, _ = self.searcher.search(q, k, nprobe or self.nprobe)
        return s, ids
