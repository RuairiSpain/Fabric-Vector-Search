"""Eventhouse (KQL database) store.

Source table: any table with an id column and a dynamic column holding the
embedding array (ideally with the Vector16 encoding policy). It is never modified.

Bulk reads and writes go through the Kusto Spark connector that Fabric notebooks
ship with (format "com.microsoft.kusto.spark.synapse.datasource"); control
commands and small queries go through azure-kusto-data.

Freshness: rows ingested after the active watermark are always searched exactly
by the search function ("unindexed" tail), so new data is findable immediately.
Partial indexing then moves them into the index, either
    * mode="scheduled"  the incremental notebook assigns (watermark, now - lag] in Spark, or
    * mode="ingest"     an update policy assigns rows as they are ingested (KQL join with
                        the centroids; best when nlist <= 4096).

Deletes: the search function only returns ids that still exist in the source, so rows
removed by .delete, .purge or retention never show up. The index tables also get the
source table's retention policy, VectorIndexManager.maintain() removes orphaned index
rows (reconcile_deletes), and delete_ids(..., purge=True) erases ids from every version
for erasure requests.

Layout: by default an Eventhouse does not skip extents on cluster_id (rows arrive in
ingestion order, so every extent holds every cluster). The IVF filter saves the vector
scoring and decoding for rows outside the probed lists, not the scan of the cluster_id
column. With partition_by_cluster=True, new index tables get a string cluster_key with a
hash partitioning policy. Search still uses numeric cluster_id: a column or policy does
not establish that every revision has the right cluster_key. See docs/07 for live checks.

Duplicates: an id can get more than one index row (re-ingested rows, ingest-mode overlap).
Search returns the newest one; maintain() collapses them (compact).

Identity: cluster_uri must match an exact HTTPS host in operator-configured trusted_hosts.
Cluster-scoped identity is the default; the generic Fabric 'kusto' audience is opt-in.
check_token() reports which audience the Fabric runtime accepted.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
import warnings
from typing import List, Optional
from urllib.parse import urlsplit

import numpy as np

from .. import kql
from ..state import IndexState, parse_iso, to_json, utcnow
from .base import IndexBusyError, StaleStateError, VectorStore
from .spark_common import assign_dataframe, collect_sample, collect_vectors, to_pandas

KUSTO_FORMAT = "com.microsoft.kusto.spark.synapse.datasource"


def _iso(value) -> str:
    """KQL-safe UTC literal, retaining any seventh fractional digit received as text."""
    from datetime import timezone as _tz
    if hasattr(value, "astimezone"):
        v = value if value.tzinfo else value.replace(tzinfo=_tz.utc)
        return v.astimezone(_tz.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    s = str(value)
    # Strings from Kusto can carry a seventh (100 ns) digit that datetime would truncate.
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{7}(?:Z|\+00:00)", s):
        parse_iso(s)
        return s.replace("+00:00", "Z")
    try:
        return _iso(parse_iso(s))
    except ValueError:
        raise ValueError(f"not an ISO-8601 timestamp: {s!r}") from None


def confirmed_active_state(rows, names) -> Optional[IndexState]:
    if not rows:
        return None
    try:
        stamps = [row["updated_at"] for row in rows]
        if len(rows) > 2 or any(not isinstance(ts, str) or not re.fullmatch(
                r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{7}", ts) for ts in stamps):
            raise ValueError
        if len(rows) == 2 and stamps[0] == stamps[1]:
            raise StaleStateError("ambiguous latest Eventhouse active state")
        if stamps != sorted(stamps, reverse=True):
            raise ValueError
        row = rows[0]
        state = IndexState.from_json(row["state"])
        v = state.index_version
        if (type(v) is not int or v < 1 or type(row["index_version"]) is not int
                or row["index_version"] != v or row["status"] != "active" or state.status != "active"
                or state.index_table not in ("", names.index(v))
                or state.centroid_table not in ("", names.centroids(v))
                or type(state.nlist) is not int or type(state.nprobe) is not int
                or not 0 < state.nprobe <= state.nlist or type(state.dim) is not int or state.dim < 1
                or state.metric not in ("cosine", "euclidean", "dotProduct")):
            raise ValueError
        if state.watermark is not None and state.watermark != "":
            if not isinstance(state.watermark, str):
                raise ValueError
            _iso(state.watermark)
        return state
    except (KeyError, ValueError, TypeError) as e:
        raise StaleStateError("Eventhouse active state does not match its generation or is invalid") from e


_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOST = re.compile(rf"{_LABEL}(?:\.{_LABEL})*", re.ASCII)
_SOVEREIGN = (".kusto.usgovcloudapi.net", ".kusto.chinacloudapi.cn")


def check_cluster_uri(uri: str, trusted_hosts=()) -> str:
    """Require an independently approved exact DNS name and a canonical HTTPS origin."""
    if not isinstance(uri, str) or "\\" in uri or any(ord(c) <= 32 or ord(c) == 127 for c in uri):
        raise ValueError("invalid Eventhouse cluster_uri")
    u = urlsplit(uri)
    host = u.hostname or ""
    if (u.scheme != "https" or not _HOST.fullmatch(host) or u.netloc.lower() not in (host, f"{host}:443")
            or u.path not in ("", "/") or "?" in uri or "#" in uri):
        raise ValueError("cluster_uri must be an HTTPS origin on port 443 without user info, path, query or fragment")
    if isinstance(trusted_hosts, str):
        raise ValueError("trusted_hosts must be a sequence of exact DNS hostnames")
    approved = {h.lower() if isinstance(h, str) else "" for h in trusted_hosts}
    if any(not _HOST.fullmatch(h) for h in approved):
        raise ValueError("trusted_hosts must contain only exact DNS hostnames")
    if host not in approved:
        raise ValueError("Eventhouse host must be explicitly approved in operator-configured trusted_hosts")
    return f"https://{host}"


def _token(audiences, used: Optional[list] = None) -> str:
    """Try only the allowed audiences, in order; used receives the audience that worked."""
    try:
        import notebookutils  # Fabric runtime
        get = notebookutils.credentials.getToken
    except ImportError:
        try:
            from notebookutils import mssparkutils  # older runtimes
            get = mssparkutils.credentials.getToken
        except ImportError as e:
            raise RuntimeError("no Fabric notebook runtime: pass a token provider to EventhouseStore") from e
    errors = []
    for audience in audiences:
        try:
            tok = get(audience)
            if used is not None:
                used[:] = [audience]
            return tok
        except Exception as e:  # noqa: BLE001 - collected and re-raised below
            errors.append(f"{audience}: {e}")
    raise RuntimeError("could not get an Eventhouse token (" + "; ".join(errors) + ")")


class EventhouseStore(VectorStore):
    requires_ingest_replay = True  # the update policy is deliberately nontransactional
    tracks_published_versions = True

    def __init__(self, spark, cluster_uri: str, database: str, source_table: str,
                 id_column: str = "id", vector_column: str = "embedding", metric: str = "cosine",
                 assign_mode: str = "scheduled", watermark_lag_minutes: int = 5,
                 keep_versions: Optional[int] = None, write_batch_rows: int = 5_000_000,
                 token_provider=None, token_audience: Optional[str] = None, trusted_hosts=(),
                 partition_by_cluster: bool = False, *, allow_generic_kusto_audience: bool = False):
        """keep_versions is ignored (VectorIndexManager(keep_versions=) decides); kept for
        compatibility. write_batch_rows: bulk writes are split into batches of about this many
        rows, each with a fresh token, so a long build does not outlive its access token.
        trusted_hosts: exact DNS names from independent operator configuration, required for all hosts.
        The default audience is the cluster origin. allow_generic_kusto_audience=True permits
        fallback to "kusto"; token_audience="kusto" pins it with the same explicit opt-in.
        partition_by_cluster: new index tables get a hash partitioning policy on a string copy of
        cluster_id. This changes storage layout, not search filtering."""
        if assign_mode not in ("scheduled", "ingest"):
            raise ValueError("assign_mode must be scheduled | ingest")
        if not isinstance(trusted_hosts, str):
            trusted_hosts = tuple(trusted_hosts)
        self.spark = spark
        self._cluster = check_cluster_uri(cluster_uri, trusted_hosts)
        if allow_generic_kusto_audience is True and urlsplit(self.cluster).hostname.endswith(_SOVEREIGN):
            raise ValueError("sovereign Kusto hosts require a cluster-scoped audience")
        allow_generic = allow_generic_kusto_audience is True
        if token_audience == "kusto":
            if not allow_generic:
                raise ValueError("the generic Kusto audience must be explicitly enabled for this approved host")
        elif token_audience is not None:
            if check_cluster_uri(token_audience, trusted_hosts) != self.cluster:
                raise ValueError("Kusto audience must match the approved cluster origin")
            token_audience = self.cluster
        audiences = ((token_audience,) if token_audience is not None
                     else (self.cluster, "kusto") if allow_generic else (self.cluster,))
        self.db = kql.check_name(database, "database")
        self.names = kql.KqlNames(source_table, id_column, vector_column)
        self.metric = metric
        self.assign_mode = assign_mode
        self.lag = int(watermark_lag_minutes)
        self.write_batch_rows = max(1, int(write_batch_rows))
        self.token_audience = token_audience
        self.partition_by_cluster = bool(partition_by_cluster)
        self._audience_used: list = []
        self._get_token = token_provider or (lambda: _token(audiences, self._audience_used))
        self._client = None
        self._centroid_cache = {}
        self._key_cache: dict = {}

    @property
    def cluster(self):
        return self._cluster

    def _partitioned(self, version: int) -> bool:
        """Whether this version's index table has the cluster_key column (it may predate the setting)."""
        v = int(version)
        if v not in self._key_cache:
            rows = self.query(kql.has_cluster_key_query(self.names, v))
            self._key_cache[v] = bool(rows and int(list(rows[0].values())[0]) > 0)
        return self._key_cache[v]

    # ------------------------------------------------------------------ kusto plumbing
    @property
    def client(self):
        if self._client is None:
            from azure.kusto.data import KustoClient, KustoConnectionStringBuilder
            kcsb = KustoConnectionStringBuilder.with_token_provider(self.cluster, self._get_token)
            self._client = KustoClient(kcsb)
        return self._client

    def cmd(self, command: str):
        return self.client.execute_mgmt(self.db, command)

    @staticmethod
    def _rows(res):
        t = res.primary_results[0]
        cols = [c.column_name for c in t.columns]
        return [dict(zip(cols, r)) for r in t.rows]

    def cmd_rows(self, command: str):
        return self._rows(self.cmd(command))

    def query(self, q: str):
        response = self.client.execute_query(self.db, q)
        # Do not use primary rows from a partial result as positive publication evidence.
        errors = getattr(response, "get_exceptions", None)
        if callable(errors) and errors():
            raise RuntimeError("Eventhouse query returned a partial or failed result")
        return self._rows(response)

    def _spark_read(self, q: str):
        return (self.spark.read.format(KUSTO_FORMAT)
                .option("kustoCluster", self.cluster).option("kustoDatabase", self.db)
                .option("kustoQuery", q).option("accessToken", self._get_token()).load())

    def _spark_write_once(self, df, table: str):
        (df.write.format(KUSTO_FORMAT)
         .option("kustoCluster", self.cluster).option("kustoDatabase", self.db)
         .option("kustoTable", table).option("accessToken", self._get_token())
         .option("tableCreateOptions", "FailIfNotExist").mode("Append").save())

    def _spark_write(self, df, table: str, rows: Optional[int] = None, key: str = "id"):
        """Append df to table in batches, each with a fresh token. df should be cached."""
        batches = max(1, math.ceil((rows or 0) / self.write_batch_rows))
        if batches == 1:
            self._spark_write_once(df, table)
            return
        from pyspark.sql import functions as F
        b = df.withColumn("_fvx_b", F.pmod(F.xxhash64(F.col(key)), F.lit(batches)))
        for i in range(batches):
            self._spark_write_once(b.where(F.col("_fvx_b") == i).drop("_fvx_b"), table)

    def setup(self):
        for c in kql.setup_commands(self.names):
            self.cmd(c)
        self.cmd(kql.exact_function(self.names, self.metric))

    # ------------------------------------------------------------------ coordination
    def acquire_lock(self, owner: str, op: str, ttl_minutes: int) -> bool:
        self._checked_command(kql.lock_acquire_command(self.names, owner, op, ttl_minutes), "lease claim")
        if self.holds_lock(owner):
            return True
        self.release_lock(owner)
        return False

    def holds_lock(self, owner: str) -> bool:
        rows = self.query(kql.lock_holder_query(self.names))
        return bool(rows and rows[0]["owner"] == owner)

    def renew_lock(self, owner: str, op: str, ttl_minutes: int) -> bool:
        # A new row for the same owner extends the expiry; the owner keeps its original claim time.
        if not self.holds_lock(owner):
            return False
        self._checked_command(kql.lock_acquire_command(self.names, owner, op, ttl_minutes), "lease renewal")
        return self.holds_lock(owner)

    def release_lock(self, owner: str) -> None:
        self._checked_command(kql.lock_release_command(self.names, owner), "lease release")

    def _checked_command(self, command, purpose):
        # Ingest-from-query can return per-extent errors in a successful management response.
        for row in self.cmd_rows(command):
            if row.get("HasErrors"):
                raise RuntimeError(f"Eventhouse {purpose} returned an ingestion error")

    def list_versions(self) -> List[int]:
        out = []
        for r in self.cmd_rows(kql.list_versions_command(self.names)):
            v = kql.version_of_table(self.names, r.get("TableName"))
            if v is not None:
                out.append(v)
        return sorted(out)

    def drift_since(self, state: IndexState) -> Optional[str]:
        return (state.extra or {}).get("build_watermark") or state.built_at

    # ------------------------------------------------------------------ discovery
    def count_source_rows(self) -> int:
        return int(self.query(kql.source_count_query(self.names))[0]["Count"])

    def capture_watermark(self) -> str:
        return _iso(self.query(f"print w = now(-{int(self.lag)}m)")[0]["w"])

    def sample_source(self, n: int, until: Optional[str] = None):
        q = kql.source_rows_query(self.names, None, _iso(until) if until else None, sample_rows=n)
        pdf = to_pandas(self._spark_read(q))
        keep, x = collect_sample(pdf)
        return pdf["id"].astype(str).values[keep], x

    # ------------------------------------------------------------------ build
    def create_version(self, version: int) -> None:
        tables = [self.names.index(version), self.names.centroids(version)]
        existing = self.cmd_rows(".show tables | where TableName in (" + ", ".join(map(kql.s, tables)) + ")")
        if existing:
            raise StaleStateError(f"Eventhouse version {version} already has tables")
        # Do not drop a number that a competing job might have just allocated.
        for c in kql.version_table_commands(self.names, version, partitioned=self.partition_by_cluster)[2:]:
            self.cmd(c)
        self._key_cache[int(version)] = self.partition_by_cluster
        self._protect(tables)
        try:
            pol = self.cmd_rows(kql.retention_policy_command(self.names))
            policy = pol[0].get("Policy") if pol else None
        except Exception:
            policy = None
        for c in kql.copy_retention_commands(self.names, version, policy):
            self.cmd(c)

    def _protect(self, tables) -> None:
        """When the source table has the SDK's row-level security, close the new index tables before any
        vector is written to them."""
        from ..._security.permissions import rls_functions, rls_policy_command
        fn = rls_functions(self.names.source_table)[1]
        if not self.cmd_rows(f".show functions | where Name == {kql.s(fn)} | project Name"):
            return
        for t in tables:
            self.cmd(rls_policy_command(t, fn))

    def write_centroids(self, version: int, centroids: np.ndarray) -> None:
        import pandas as pd
        pdf = pd.DataFrame({"cluster_id": np.arange(len(centroids), dtype="int32"),
                            "centroid": [json.dumps([float(v) for v in c]) for c in centroids],
                            "list_size": np.zeros(len(centroids), dtype="int64")})
        df = self.spark.createDataFrame(pdf, "cluster_id int, centroid string, list_size long")
        self._spark_write_once(df, self.names.centroids(version))
        self._centroid_cache[version] = np.asarray(centroids, dtype="float32")

    def _ordered_schema(self, version):
        table = kql._q(self.names.index(version))
        rows = self.query(f"{table} | getschema | where ColumnName in ('source_at', 'write_id') | count")
        return bool(rows and rows[0]["Count"] == 2)

    def _require_ordered_schema(self, version):
        if not self._ordered_schema(version):
            raise StaleStateError(f"Eventhouse v{version} lacks source revision metadata; run full_index")

    def _assignment_source(self, after, until):
        return self._spark_read(kql.source_rows_query(self.names, _iso(after) if after else None,
                                                     _iso(until) if until else None)).cache()

    def _unassignable_ids(self, src, out, assigned: int, expected: int) -> List[str]:
        """Ids whose latest vector is invalid (wrong length, not finite, or zero for cosine).

        A few are set aside so that the rest can be indexed. Many at once usually means that the
        embedding model or its dimension changed, so that still stops the job."""
        bad = expected - assigned
        if bad == 0:
            return []
        limit = max(100, min(expected // 10, 100_000))
        if not 0 < bad <= limit:
            raise RuntimeError(f"Eventhouse could assign only {assigned} of {expected} latest revisions (at most "
                               f"{limit} invalid vectors are set aside); check the source vectors and their "
                               "dimension; watermark unchanged")
        return [str(r["id"]) for r in src.select("id").join(out.select("id"), "id", "left_anti").collect()]

    def _remove_superseded(self, version: int, ids, until: str, batch: int = 1_000) -> None:
        """Delete the older index rows of ids whose latest revision cannot be indexed. Otherwise the
        outdated vector would be returned again once the watermark passes the invalid revision."""
        table = self.names.index(version)
        for i in range(0, len(ids), batch):
            part = ids[i:i + batch]
            self._checked_command(kql.delete_superseded_rows_command(table, part, until), "outdated row delete")
            left = self.query(kql.superseded_rows_query(table, part, until) + " | count")
            if len(left) != 1 or left[0].get("Count") != 0:
                raise RuntimeError("Eventhouse did not confirm the removal of outdated index rows; watermark unchanged")

    def assign_and_write(self, version: int, centroids: np.ndarray, after: Optional[str], until: Optional[str]) -> int:
        from pyspark.sql import functions as F
        self._require_ordered_schema(version)
        src = self._assignment_source(after, until)
        out = None
        try:
            if src.where("source_at IS NULL OR source_at = '' OR variants > 1").take(1):
                raise RuntimeError("Eventhouse cannot order source revisions: missing ingestion time or "
                                   "different vectors share the latest ingestion timestamp; watermark unchanged")
            expected = src.count()
            out = assign_dataframe(self.spark, src, centroids, self.metric, "id", "embedding", source_order=True).cache()
            n = out.count()
            invalid = self._unassignable_ids(src, out, n, expected)
            if n:
                # Kusto connector writes arrays as dynamic via JSON text
                marker = uuid.uuid4().hex
                w = out.withColumn("embedding", F.to_json("embedding"))
                columns = ["id", "cluster_id", "embedding", "indexed_at"]
                if self._partitioned(version):
                    w = w.withColumn("cluster_key", F.col("cluster_id").cast("string"))
                    columns.append("cluster_key")
                w = w.withColumn("write_id", F.lit(marker)).select(*columns, "source_at", "write_id")
                self._spark_write(w, self.names.index(version), rows=n)
                visible = self.query(kql.write_visibility_query(self.names.index(version), marker))
                confirmed = int(visible[0]["Count"]) if visible else 0
                if confirmed != n:
                    raise RuntimeError(f"Eventhouse assignment confirmed {confirmed} of {n} rows; "
                                       "watermark left unchanged for replay")
            if invalid:
                if after and until:
                    self._remove_superseded(version, invalid, _iso(until))
                self.log("invalid_vectors_skipped", version, {"count": len(invalid), "ids": invalid[:100]})
                warnings.warn(f"{len(invalid)} source rows have an invalid vector and are not in the index, for "
                              f"example ids {invalid[:5]}; ingest a corrected row to index them", RuntimeWarning)
        finally:
            if out is not None:
                out.unpersist()
            src.unpersist()
        return n

    def finalize_layout(self, version: int) -> None:
        pass  # see "Layout" in the module docstring (partition_by_cluster)

    # Kusto management commands do not offer cross-command transactions or conditional function DDL.
    @staticmethod
    def _state_signature(state):
        if state is None:
            return None
        canonical = json.dumps(json.loads(state.to_json()), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _check_publication(self, owner, expected):
        if not self.holds_lock(owner):
            raise StaleStateError("Eventhouse lease was lost during publication")
        current = self.read_state()
        if self._state_signature(current) != expected:
            raise StaleStateError("Eventhouse active state changed during publication")
        return current

    def _read_pending_publication(self):
        table = kql._q(self.names.state)
        rows = self.query(f"""
            let completed = {table} | where status == 'active'
                | project id = tostring(state.extra._publication_id) | where isnotempty(id);
            {table} | where status == 'publishing'
            | extend id = tostring(state.extra._publication_id)
            | join kind=leftanti (completed) on id | top 2 by updated_at desc | project state
        """)
        if len(rows) > 1:
            raise StaleStateError("multiple incomplete Eventhouse publications; reconcile them before continuing")
        return IndexState.from_json(rows[0]["state"]) if rows else None

    def _resume_publication(self, pending, owner):
        extra = pending.extra
        expected = extra["_publication_expected"]
        previous = self._check_publication(owner, expected)
        pending_id = extra["_publication_id"]
        v = pending.index_version
        if extra.get("_publication_rollback"):
            self._check_rollback_target(pending)
        ordered = self._ordered_schema(v)

        def guard():
            self._check_publication(owner, expected)
            journal = self._read_pending_publication()
            if journal is None or journal.extra.get("_publication_id") != pending_id:
                raise StaleStateError("Eventhouse publication record changed")

        def command(c):
            guard()
            self.cmd(c)

        if extra["_publication_enable_ingest"] and ordered:
            command(kql.assign_function(self.names, v, pending.metric, partitioned=self._partitioned(v)))
            command(kql.enable_update_policy(self.names, v))
            extra["policy_enabled_at"] = self.capture_watermark_now()
            extra.pop("catchup_done", None)
        command(kql.search_function(self.names, v, pending.nprobe, _iso(pending.watermark), pending.metric,
                                    ordered=ordered))
        command(kql.search_rows_function(self.names, pending.nprobe))
        guard()
        pending.status = "active"
        for field in ("_publication_expected", "_publication_enable_ingest", "_publication_rollback"):
            extra.pop(field, None)
        self.write_state(pending)
        active = self.read_state()
        if self._state_signature(active) != self._state_signature(pending):
            raise StaleStateError("Eventhouse publication was not confirmed")
        if (previous is not None and previous.index_version != v and (previous.extra or {}).get("policy_enabled_at")):
            # This cleanup is not required for correctness. The old policy is also dropped with its table.
            try:
                self._check_publication(owner, self._state_signature(active))
                self.cmd(kql.disable_update_policy(self.names, previous.index_version))
            except Exception as e:
                warnings.warn(f"Eventhouse cutover completed but could not disable the previous update policy: {e}",
                              RuntimeWarning)
        return active

    def recover_publication(self, owner: str) -> None:
        pending = self._read_pending_publication()
        if pending is not None:
            self._resume_publication(pending, owner)

    def _publish(self, state, previous, owner, *, activate, rollback=False):
        expected = self._state_signature(previous)
        self._check_publication(owner, expected)
        if self._read_pending_publication() is not None:
            raise StaleStateError("recover the pending Eventhouse publication before starting another")
        pending = IndexState.from_json(state.to_json())
        pending.status = "publishing"
        if activate:
            pending.activated_at = utcnow().isoformat()
        pending.extra = dict(pending.extra or {}, _publication_id=uuid.uuid4().hex,
                             _publication_expected=expected,
                             _publication_enable_ingest=activate and self.assign_mode == "ingest")
        if rollback:
            pending.extra["_publication_rollback"] = True
        if activate:
            pending.extra.pop("policy_enabled_at", None)
            pending.extra.pop("catchup_done", None)
        self._check_publication(owner, expected)
        self.write_state(pending)
        active = self._resume_publication(pending, owner)
        state.status, state.activated_at, state.extra = active.status, active.activated_at, active.extra

    def publish_activation(self, state, previous, owner):
        if previous is not None and state.index_version <= previous.index_version:
            raise StaleStateError("Eventhouse activation must publish a newer version")
        self._check_publication(owner, self._state_signature(previous))
        if state.status != "building" or self._historical_state(state.index_version) is not None:
            raise StaleStateError("Eventhouse activation requires a freshly built unpublished generation")
        self._require_ordered_schema(state.index_version)
        self._publish(state, previous, owner, activate=True)

    def publish_watermark(self, state, expected, owner):
        if state.index_version != expected.index_version:
            raise StaleStateError("Eventhouse watermark must update the active version")
        self._require_ordered_schema(state.index_version)
        self._publish(state, expected, owner, activate=False)

    def _historical_state(self, version):
        rows = self.query(f"{kql._q(self.names.state)} | where status == 'active' and index_version == {int(version)} "
                          "| top 2 by updated_at desc | project state, updated_at")
        if not rows:
            return None
        if len(rows) > 1 and rows[0]["updated_at"] == rows[1]["updated_at"]:
            raise StaleStateError("ambiguous Eventhouse generation checkpoint")
        state = IndexState.from_json(rows[0]["state"])
        if state.index_version != int(version) or state.status != "active":
            raise StaleStateError("Eventhouse historical state does not match its generation")
        return state

    def generation_floor(self) -> int:
        rows = self.query(f"{kql._q(self.names.state)} | summarize max(index_version)")
        if len(rows) != 1:
            raise StaleStateError("Eventhouse generation high-water mark is unknown")
        return int(rows[0]["max_index_version"] or 0)

    def published_versions(self) -> Optional[List[int]]:
        published = {int(r["index_version"]) for r in self.query(kql.published_versions_query(self.names))}
        return [v for v in self.list_versions() if v in published]

    def _rollback_centroids(self, version):
        table = kql._q(self.names.centroids(version))
        rows = self.query(f"{table} | order by cluster_id asc | project cluster_id, centroid")
        if any(int(r["cluster_id"]) != i for i, r in enumerate(rows)):
            raise StaleStateError("Eventhouse rollback centroid cluster IDs are incomplete or ambiguous")
        return np.asarray([json.loads(r["centroid"]) if isinstance(r["centroid"], str) else r["centroid"]
                           for r in rows], dtype="float32")

    def _check_retained_index(self, state):
        # Published state has counters, not a manifest of the IDs and revisions it covered.
        raise StaleStateError(f"Eventhouse v{state.index_version} has no verifiable coverage at its saved checkpoint; "
                              "keep retained generations and build a fresh one")

    def _check_rollback_target(self, state):
        version = state.index_version
        try:
            _iso(state.watermark)
        except (TypeError, ValueError) as e:
            raise StaleStateError("Eventhouse rollback checkpoint has no usable watermark") from e
        if state.metric != self.metric or not (state.dim > 0 and 0 < state.nprobe <= state.nlist):
            raise StaleStateError("Eventhouse rollback checkpoint is incompatible with this index")
        tables = [self.names.index(version), self.names.centroids(version)]
        found = self.cmd_rows(".show tables | where TableName in (" + ", ".join(map(kql.s, tables)) + ")")
        if {row["TableName"] for row in found} != set(tables):
            raise StaleStateError(f"Eventhouse rollback target v{version} is no longer retained")
        centroids = self._rollback_centroids(version)
        if centroids.shape != (state.nlist, state.dim) or not np.isfinite(centroids).all():
            raise StaleStateError("Eventhouse rollback centroids are incomplete or invalid")
        if not self._ordered_schema(version) and self.query(kql.duplicate_ids_query(self.names, version, limit=1)):
            raise StaleStateError("cannot roll back to an Eventhouse version with unordered duplicate IDs; rebuild")
        self._check_retained_index(state)

    def _publish_direct(self, state, previous, *, activate):
        owner = uuid.uuid4().hex
        if not self.acquire_lock(owner, "publish", 240):
            raise IndexBusyError("another job holds the Eventhouse index lease")
        try:
            self.recover_publication(owner)
            if activate:
                self._check_publication(owner, self._state_signature(previous))
                historical = self._historical_state(state.index_version)
                if historical is not None:
                    if previous is None or state.index_version == previous.index_version:
                        raise StaleStateError("cannot reactivate a published generation without a distinct active state")
                    # Always use the stored checkpoint, including roll-forward after a rollback.
                    self._check_rollback_target(historical)
                    self._publish(historical, previous, owner, activate=True, rollback=True)
                    state.__dict__.update(vars(historical))
                elif previous is not None and state.index_version < previous.index_version:
                    raise StaleStateError("rollback target was not a previously published Eventhouse version")
                else:
                    raise StaleStateError("direct activation cannot prove generation coverage; use full_index")
            else:
                self.publish_watermark(state, previous, owner)
        finally:
            self.release_lock(owner)

    def activate(self, state: IndexState, previous: Optional[IndexState]) -> None:
        """Request historical activation; Eventhouse refuses it without retained coverage evidence."""
        self._publish_direct(state, previous, activate=True)

    def capture_watermark_now(self) -> str:
        return _iso(self.query("print w = now()")[0]["w"])

    def set_watermark(self, state: IndexState) -> None:
        current = self.read_state()
        if current is None or current.index_version != state.index_version:
            raise StaleStateError("cannot update an inactive Eventhouse version")
        self._publish_direct(state, current, activate=False)

    def drop_version(self, version: int) -> None:
        owner = uuid.uuid4().hex
        if not self.acquire_lock(owner, "drop_version", 240):
            raise IndexBusyError("another job holds the Eventhouse index lease")
        try:
            current = self.read_state()
            if current is None:
                raise StaleStateError("Eventhouse active generation is unknown; refusing to prune")
            self.drop_retained_version(version, current, owner)
        finally:
            self.release_lock(owner)

    def drop_retained_version(self, version: int, expected: IndexState, owner: str) -> None:
        """Drop a superseded version. It must have been published once: tables of a failed or foreign
        build are left for an operator. Rollback proof is not needed, since the index is derived data
        and Eventhouse does not reactivate old versions."""
        signature = self._state_signature(expected)
        if expected.index_version == int(version):
            raise StaleStateError(f"version {version} is the active index; refusing to drop it")

        def guard():
            self._check_publication(owner, signature)
            if self._read_pending_publication() is not None:
                raise StaleStateError("Eventhouse publication is pending; refusing to prune")

        guard()
        if self._historical_state(version) is None:
            raise StaleStateError("refusing to automatically drop an unpublished Eventhouse version")
        for c in kql.drop_version_commands(self.names, version):
            guard()
            self.cmd(c)
        self._centroid_cache.pop(int(version), None)
        self._key_cache.pop(int(version), None)

    # ------------------------------------------------------------------ deletes
    def check_token(self) -> dict:
        """Get a token the way the store does and report the audience that worked and the token's
        'aud' claim (decoded for display only, not verified). Run it once in a new workspace."""
        import base64
        tok = self._get_token()
        aud = None
        try:
            part = tok.split(".")[1]
            aud = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))).get("aud")
        except Exception:  # noqa: BLE001 - not a JWT (e.g. a test token)
            pass
        return {"audience_requested": (self._audience_used or [self.token_audience or self.cluster])[0],
                "token_aud": aud, "cluster": self.cluster}

    def collapse_duplicates(self, version: int, batch: int = 5_000, *, max_batches: int = 10) -> int:
        """Compact a bounded slice; count distinct IDs only after verifying copy and delete."""
        if not 1 <= batch <= 5_000 or not 1 <= max_batches <= 100:
            raise ValueError("compaction requires batch in 1..5000 and max_batches in 1..100")
        self._require_ordered_schema(version)
        state = self.read_state()
        if state is None or state.index_version != version:
            raise StaleStateError("only the active Eventhouse generation can be compacted")
        watermark = _iso(state.watermark)
        compacted = set()
        t = self.names.index(version)
        cutoff = _iso(self.query("print t = now()")[0]["t"])
        for _ in range(max_batches):
            ids = [r["id"] for r in self.query(kql.duplicate_ids_query(
                self.names, version, batch, cutoff_iso=cutoff, watermark_iso=watermark))]
            if not ids:
                break
            if len(ids) > batch or len(ids) != len(set(ids)) or compacted.intersection(ids):
                raise RuntimeError("Eventhouse duplicate compaction: unexpected or repeated candidate IDs")
            marker = uuid.uuid4().hex
            copy = kql.copy_latest_rows_command(
                self.names, version, ids, cutoff_iso=cutoff, watermark_iso=watermark,
                write_id=marker, partitioned=self._partitioned(version))
            self._checked_command(copy, "duplicate compaction copy")
            visible = self.query(kql.write_visibility_query(t, marker, by_id=True))
            if {r["id"]: int(r["copies"]) for r in visible} != dict.fromkeys(ids, 1):
                raise RuntimeError("Eventhouse duplicate compaction: not all replacements were confirmed; "
                                   "originals retained")
            if self._state_signature(self.read_state()) != self._state_signature(state):
                raise StaleStateError("Eventhouse active state changed during compaction; originals retained")
            self._checked_command(kql.delete_older_rows_command(t, ids, cutoff, watermark, marker),
                                  "duplicate compaction delete")
            original = kql.compaction_originals_query(t, ids, cutoff, watermark, marker)
            remaining = self.query(f"{original} | count")
            if len(remaining) != 1 or remaining[0].get("Count") != 0:
                raise RuntimeError("Eventhouse duplicate compaction: removal of originals was not confirmed")
            visible = self.query(kql.write_visibility_query(t, marker, by_id=True))
            if {r["id"]: int(r["copies"]) for r in visible} != dict.fromkeys(ids, 1):
                raise RuntimeError("Eventhouse duplicate compaction: replacements were not confirmed after delete")
            compacted.update(ids)
            if len(ids) < batch:
                break
        return len(compacted)

    def reconcile_deletes(self, version: int, purge: bool = False, batch: int = 10_000) -> int:
        """Remove index rows whose source row is gone (from every version that exists)."""
        removed = 0
        while True:
            ids = [r["id"] for r in self.query(kql.orphan_ids_query(self.names, version, batch))]
            if not ids:
                return removed
            removed += self.delete_ids(ids, purge=purge)
            if len(ids) < batch:
                return removed

    def delete_ids(self, ids, purge: bool = False, batch: int = 1_000) -> int:
        ids = [str(i) for i in ids]
        versions = self.list_versions()
        for v in versions:
            for i in range(0, len(ids), batch):
                self.cmd(kql.delete_ids_command(self.names.index(v), ids[i:i + batch], purge=purge, database=self.db))
        return len(ids)

    # ------------------------------------------------------------------ state
    def read_state(self) -> Optional[IndexState]:
        try:
            rows = self.query(kql.state_query(self.names))
        except Exception as e:
            if "Failed to resolve" in str(e) or "not found" in str(e).lower():
                return None                      # state table not created yet
            raise
        return confirmed_active_state(rows, self.names)

    def write_state(self, state: IndexState) -> None:
        self._checked_command(kql.write_state_command(
            self.names, state.index_version, state.status, state.to_json()), "state write")

    def log(self, action: str, version: int, details: dict) -> None:
        self.cmd(kql.log_command(self.names, action, version, to_json(details)))

    # ------------------------------------------------------------------ health inputs
    def load_centroids(self, version: int) -> np.ndarray:
        if version not in self._centroid_cache:
            rows = self.query(kql.centroids_query(self.names, version))
            self._centroid_cache[version] = np.asarray(
                [json.loads(r["centroid"]) if isinstance(r["centroid"], str) else r["centroid"] for r in rows],
                dtype="float32")
        return self._centroid_cache[version]

    def list_sizes(self, version: int, nlist: Optional[int]) -> np.ndarray:
        rows = self.query(kql.list_sizes_query(self.names, version))
        k = max(nlist or 0, len(self.load_centroids(version)))
        sizes = np.zeros(k, dtype="int64")
        for r in rows:
            sizes[int(r["cluster_id"])] = int(r["list_size"])
        return sizes

    def sample_index(self, version: int, n: int, since: Optional[str] = None):
        pdf = to_pandas(self._spark_read(kql.sample_index_query(self.names, version, n, _iso(since) if since else None)))
        if not len(pdf):
            return np.zeros((0, 0), "float32"), np.zeros(0, "int64")
        x = collect_vectors(pdf)
        if self.metric == "cosine":          # ingest-time rows are stored raw; re-normalise
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return x, pdf["cluster_id"].values.astype("int64")

    def sample_recent_source(self, since: str, n: int) -> np.ndarray:
        pdf = to_pandas(self._spark_read(kql.source_rows_query(self.names, _iso(since), None, sample_rows=n)))
        return collect_sample(pdf)[1]

    # ------------------------------------------------------------------ search
    @staticmethod
    def _vec(query) -> str:
        q = np.asarray(query, dtype="float32")
        if q.ndim != 1 or not np.isfinite(q).all():
            raise ValueError("query must be one finite vector")
        return json.dumps([float(v) for v in q])

    def search(self, query: np.ndarray, k: int = 10, nprobe: Optional[int] = None):
        import pandas as pd
        np_arg = f", {int(nprobe)}" if nprobe else ""
        rows = self.query(f"{kql._q(self.names.search_fn)}(dynamic({self._vec(query)}), {int(k)}{np_arg})")
        return pd.DataFrame(rows, columns=["id", "score", "source"])

    def search_exact(self, query: np.ndarray, k: int = 10):
        import pandas as pd
        rows = self.query(f"{kql._q(self.names.search_exact_fn)}(dynamic({self._vec(query)}), {int(k)})")
        return pd.DataFrame(rows, columns=["id", "score"])
