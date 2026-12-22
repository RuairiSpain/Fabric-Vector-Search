"""KQL command templates for the Eventhouse sidecar index.

Design: the user's table is never altered. The index lives in sidecar objects
named after it, e.g. for source table `Docs`:

    Docs_VecIndex_v3        id, cluster_id, embedding (Vector16), indexed_at
    Docs_VecCentroids_v3    cluster_id, centroid (Vector16), list_size
    Docs_VecState           append-only log of IndexState JSON (one row per change)
    Docs_VecLog             append-only operations / health log
    Docs_VecLock            append-only lease log: one maintenance job at a time
    Docs_VecSearch(q, k, nprobe)        approximate search  (constants baked in at activation)
    Docs_VecSearchRows(q, k, nprobe)    same, joined back to the source rows
    Docs_VecSearchExact(q, k)           brute force, for validation and small tables
    Docs_VecAssign_v3()                 optional ingest-time assignment (update policy)

Activating a version = re-creating the search functions with the new version,
nprobe and watermark baked in as literals. That swap is a single metadata
operation, so queries always see one consistent index.

Cosine: KQL search uses series_cosine_similarity, which is scale-invariant, so
results are correct whether a stored vector was normalised by Python (full and
incremental jobs) or stored raw (ingest-time update policy). Centroids are unit
vectors, so list routing is also a true cosine ranking.

Freshness and deletes: an id re-ingested after the watermark is scored only from
its newest source row (its older index rows are skipped); duplicate index rows for
one id count once (the most recently indexed); and the search function only
returns ids that still exist in the source table, so rows removed by .delete,
.purge or retention are never returned, even before the sidecar is cleaned.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BAD_NAME_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_CTRL_IN_STR = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def check_name(name: str, what: str = "name") -> str:
    """Reject names that cannot be a Kusto entity name (empty, too long, control characters)."""
    if not isinstance(name, str) or not name or len(name) > 1024 or _BAD_NAME_CHARS.search(name):
        raise ValueError(f"invalid {what}: {name!r}")
    return name


def _q(name: str) -> str:
    """Quote an identifier if needed: ['...'] with backslash and quote escaped."""
    check_name(name)
    if _IDENT.match(name):
        return name
    return "['" + name.replace("\\", "\\\\").replace("'", "\\'") + "']"


def s(value) -> str:
    """KQL string literal (double-quoted, escaped). Control characters other than \\n, \\r, \\t are refused."""
    v = str(value)
    if _CTRL_IN_STR.search(v):
        raise ValueError(f"control characters are not allowed in a KQL string: {v!r}")
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace(
        "\r", "\\r").replace("\t", "\\t") + '"'


def verbatim(text: str) -> str:
    """KQL verbatim string @'...': only ' needs escaping (doubled)."""
    return "@'" + str(text).replace("'", "''") + "'"


@dataclass
class KqlNames:
    source_table: str
    id_column: str
    vector_column: str
    prefix: str = ""

    def __post_init__(self):
        check_name(self.source_table, "source table")
        check_name(self.id_column, "id column")
        check_name(self.vector_column, "vector column")
        if not self.prefix:
            self.prefix = f"{self.source_table}_Vec"
        check_name(self.prefix, "prefix")

    @property
    def state(self): return f"{self.prefix}State"
    @property
    def log(self): return f"{self.prefix}Log"
    @property
    def lock(self): return f"{self.prefix}Lock"
    def index(self, v: int): return f"{self.prefix}Index_v{int(v)}"
    def centroids(self, v: int): return f"{self.prefix}Centroids_v{int(v)}"
    def assign_fn(self, v: int): return f"{self.prefix}Assign_v{int(v)}"
    @property
    def search_fn(self): return f"{self.prefix}Search"
    @property
    def search_rows_fn(self): return f"{self.prefix}SearchRows"
    @property
    def search_exact_fn(self): return f"{self.prefix}SearchExact"


def setup_commands(n: KqlNames):
    return [
        f".create-merge table {_q(n.state)} (index_version:int, status:string, updated_at:datetime, state:dynamic)",
        f".create-merge table {_q(n.log)} (ts:datetime, action:string, index_version:int, details:dynamic)",
        f".create-merge table {_q(n.lock)} (owner:string, op:string, acquired_at:datetime, expires_at:datetime, "
        f"released:bool)",
        _exact_fn(n),
    ]


def version_table_commands(n: KqlNames, v: int, partitioned: bool = False, partitions: int = 256):
    """Create the version's tables from scratch. The drops make a retry after a failed build start
    clean: .create-merge alone keeps the rows the failed attempt already wrote.

    partitioned: add cluster_key (cluster_id as text) with a hash partitioning policy on it.
    This changes the storage layout only; search does not rely on the string key.
    Partitioning runs in the background
    after ingestion; measure with the queries in docs/07 before relying on it."""
    key = ", cluster_key:string" if partitioned else ""
    out = [
        f".drop table {_q(n.index(v))} ifexists",
        f".drop table {_q(n.centroids(v))} ifexists",
        f".create table {_q(n.index(v))} (id:string, cluster_id:int, embedding:dynamic, indexed_at:datetime"
        f"{key}, source_at:string, write_id:string)",
        f".alter column {_q(n.index(v))}.embedding policy encoding type='Vector16'",
        f".create table {_q(n.centroids(v))} (cluster_id:int, centroid:dynamic, list_size:long)",
        f".alter column {_q(n.centroids(v))}.centroid policy encoding type='Vector16'",
        f".alter table {_q(n.index(v))} policy ingestiontime true",
    ]
    if partitioned:
        pol = json.dumps({"PartitionKeys": [{"ColumnName": "cluster_key", "Kind": "Hash", "Properties": {
            "Function": "XxHash64", "MaxPartitionCount": int(partitions), "Seed": 1,
            "PartitionAssignmentMode": "Uniform"}}]})
        out.append(f".alter table {_q(n.index(v))} policy partitioning {verbatim(pol)}")
    return out


def has_cluster_key_query(n: KqlNames, v: int) -> str:
    return f"{_q(n.index(v))} | getschema | where ColumnName == 'cluster_key' | count"


def _score_expr(metric: str, vec: str, q: str = "q") -> str:
    if metric == "cosine":
        return f"series_cosine_similarity({q}, {vec})"
    # negative squared euclidean distance so that "higher is closer" everywhere
    return f"-(series_dot_product({vec}, {vec}) + series_dot_product({q}, {q}) - 2.0 * series_dot_product({q}, {vec}))"


def search_function(n: KqlNames, v: int, nprobe: int, watermark_iso: str, metric: str = "cosine",
                    include_tail: bool = True, partitioned: bool = False, ordered: bool = True) -> str:
    """Use numeric probes regardless of layout; retain partitioned for call compatibility."""
    src, idc, vc = _q(n.source_table), _q(n.id_column), _q(n.vector_column)
    tail_lets, skip_tail, union = "", "", "indexed"
    if include_tail:
        tail_lets = f"""
    let tail_rows = materialize({src}
        | where ingestion_time() > datetime({watermark_iso})
        | where isnotempty({vc})
        | project id = tostring({idc}), embedding = todynamic({vc}), _it = ingestion_time()
        {_source_revisions()});
    let tail_ids = tail_rows | distinct id;
    let tail = tail_rows
        | where variants == 1
        | extend score = {_score_expr(metric, 'embedding')}
        | project id, score, source = "unindexed"
        | sort by score desc, id asc | take k;"""
        skip_tail = "\n        | join kind=leftanti (tail_ids) on id"
        union = "union indexed, tail"
    probe_filter = "cluster_id in (probes)"
    table = _q(n.index(v))
    if ordered:
        checkpoint = f" and todatetime(source_at) <= datetime({watermark_iso})" if include_tail else ""
        candidates = f"{table} | where {probe_filter} | project id"
        indexed = f"""{table}
        | where isnotempty(source_at){checkpoint}
        | join kind=leftsemi hint.shufflekey=id ({candidates}) on id{skip_tail}
        | summarize arg_max(source_at, cluster_id, embedding) by id
        | where {probe_filter}
        | extend score = {_score_expr(metric, 'embedding')}"""
    else:  # rollback to a legacy table verified to contain at most one row per id
        indexed = f"""{table}
        | where {probe_filter}{skip_tail}
        | extend score = {_score_expr(metric, 'embedding')}
        | summarize arg_max(indexed_at, score) by id"""
    return f""".create-or-alter function with (folder="VecIndex", docstring="e-means IVF {metric} search over {n.source_table}; index v{int(v)}; rows ingested after {watermark_iso} are scanned exactly")
{_q(n.search_fn)}(q:dynamic, k:int={10}, nprobe:int={int(nprobe)}) {{{tail_lets}
    let probes = materialize({_q(n.centroids(v))}
        | extend s = {_score_expr(metric, 'centroid')}
        | project s, cluster_id
        | sort by s desc, cluster_id asc | take nprobe
        | project cluster_id);
    let indexed = {indexed}
        | project id, score, source = "index"
        | sort by score desc, id asc | take k;
    let cand = materialize({union}
        | summarize arg_max(score, source) by id);
    cand
    | join kind=leftsemi ({src} | project id = tostring({idc}) | where id in ((cand | project id))) on id
    | sort by score desc, id asc | take k
}}"""


def search_rows_function(n: KqlNames, nprobe: int) -> str:
    src, idc = _q(n.source_table), _q(n.id_column)
    return f""".create-or-alter function with (folder="VecIndex", docstring="Approximate search returning the matching source rows")
{_q(n.search_rows_fn)}(q:dynamic, k:int=10, nprobe:int={int(nprobe)}) {{
    let hits = materialize({_q(n.search_fn)}(q, k, nprobe));
    {src}
    | extend id = tostring({idc}), _fvx_source_at = ingestion_time()
    | where id in ((hits | project id))
    | summarize arg_max(_fvx_source_at, *) by id
    | project-away _fvx_source_at
    | lookup kind=inner (hits) on id
    | sort by score desc, id asc
}}"""


def _exact_fn(n: KqlNames, metric: str = "cosine") -> str:
    src, idc, vc = _q(n.source_table), _q(n.id_column), _q(n.vector_column)
    return f""".create-or-alter function with (folder="VecIndex", docstring="Exact (brute-force) search over {n.source_table}: ground truth for validation")
{_q(n.search_exact_fn)}(q:dynamic, k:int=10) {{
    {src}
    | where isnotempty({vc})
    | project id = tostring({idc}), embedding = todynamic({vc}), _it = ingestion_time()
    {_source_revisions()}
    | where variants == 1
    | extend score = {_score_expr(metric, 'embedding')}
    | project id, score
    | sort by score desc, id asc | take k
}}"""


def exact_function(n: KqlNames, metric: str = "cosine") -> str:
    return _exact_fn(n, metric)


def assign_function(n: KqlNames, v: int, metric: str = "cosine", partitioned: bool = False) -> str:
    """Ingest-time assignment for an update policy: each new row -> nearest centroid.

    Cost per ingested batch = rows x nlist similarity computations. Recommended
    when nlist <= 4096 and ingestion batches are moderate; otherwise use the
    scheduled incremental notebook instead.
    """
    src, idc, vc = _q(n.source_table), _q(n.id_column), _q(n.vector_column)
    score = _score_expr(metric, "centroid", q="v")
    key = ", cluster_key = tostring(toint(cluster_id))" if partitioned else ""
    return f""".create-or-alter function with (folder="VecIndex", docstring="Update-policy assignment of new {n.source_table} rows to index v{int(v)}")
{_q(n.assign_fn(v))}() {{
    {src}
    | where isnotempty({vc})
    | project id = tostring({idc}), embedding = todynamic({vc}), _it = ingestion_time()
    {_source_revisions()}
    | where variants == 1 and isnotempty(source_at)
    | project id, v = embedding, source_at, _j = 1
    | join kind=inner hint.strategy=broadcast ({_q(n.centroids(v))} | project cluster_id, centroid, _j = 1) on _j
    | extend s = {score}
    | summarize arg_max(s, cluster_id, v, source_at) by id
    | project id, cluster_id = toint(cluster_id), embedding = v, indexed_at = now(){key}, source_at, write_id = ""
}}"""


def enable_update_policy(n: KqlNames, v: int) -> str:
    policy = json.dumps([{"IsEnabled": True, "Source": n.source_table, "Query": f"{_q(n.assign_fn(v))}()",
                          "IsTransactional": False, "PropagateIngestionProperties": False}])
    return f".alter table {_q(n.index(v))} policy update {verbatim(policy)}"


def disable_update_policy(n: KqlNames, v: int) -> str:
    return f".delete table {_q(n.index(v))} policy update"


def drop_version_commands(n: KqlNames, v: int):
    # The index table goes first: its update policy calls the assign function and reads the centroids.
    return [
        f".drop table {_q(n.index(v))} ifexists",
        f".drop table {_q(n.centroids(v))} ifexists",
        f".drop function {_q(n.assign_fn(v))} ifexists",
    ]


def list_versions_command(n: KqlNames) -> str:
    """Table names of every index version that exists (for cleanup)."""
    return f".show tables | where TableName startswith {s(n.prefix + 'Index_v')} | project TableName"


def version_of_table(n: KqlNames, table: str) -> Optional[int]:
    m = re.fullmatch(re.escape(n.prefix + "Index_v") + r"(\d+)", table or "")
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------- retention and deletes
def retention_policy_command(n: KqlNames) -> str:
    return f".show table {_q(n.source_table)} policy retention"


def copy_retention_commands(n: KqlNames, v: int, policy_json: Optional[str]) -> List[str]:
    """Give the version tables the source table's retention, so expired source rows also expire
    in the index. No table-level policy on the source means both inherit the database's."""
    if not policy_json or str(policy_json).strip() in ("", "null"):
        return []
    p = json.loads(policy_json) if isinstance(policy_json, str) else policy_json
    body = json.dumps({k: p[k] for k in ("SoftDeletePeriod", "Recoverability") if k in p})
    return [f".alter table {_q(n.index(v))} policy retention {s(body)}"]


def orphan_ids_query(n: KqlNames, v: int, limit: int = 100_000) -> str:
    """Index ids that no longer exist in the source (deleted, purged or expired)."""
    return (f"{_q(n.index(v))} | distinct id | join kind=leftanti ({_q(n.source_table)} | project id = "
            f"tostring({_q(n.id_column)}) | distinct id) on id | take {int(limit)}")


def published_versions_query(n: KqlNames) -> str:
    """Every version that has been active."""
    return f"{_q(n.state)} | where status == 'active' | distinct index_version"


def superseded_rows_query(table: str, ids: Iterable[str], until_iso: str) -> str:
    """Index rows of these ids whose source revision is at or before until_iso."""
    lst = ", ".join(s(i) for i in ids)
    return f"{_q(table)} | where id in ({lst}) and todatetime(source_at) <= datetime({until_iso})"


def delete_superseded_rows_command(table: str, ids: Iterable[str], until_iso: str) -> str:
    return f".delete table {_q(table)} records <| {superseded_rows_query(table, ids, until_iso)}"


def delete_ids_command(table: str, ids: Iterable[str], purge: bool = False, database: Optional[str] = None) -> str:
    """.delete (soft) or .purge (hard, for erasure requests) of index rows by id."""
    lst = ", ".join(s(i) for i in ids)
    if purge:
        if not database:
            raise ValueError("purge needs the database name")
        return (f".purge table {_q(table)} records in database {_q(database)} with (noregrets='true') "
                f"<| where id in ({lst})")
    return f".delete table {_q(table)} records <| {_q(table)} | where id in ({lst})"


def _compaction_scope(cutoff_iso: str, watermark_iso: str) -> str:
    return (f"ingestion_time() < datetime({cutoff_iso}) "
            f"and todatetime(source_at) <= datetime({watermark_iso})")


def duplicate_ids_query(n: KqlNames, v: int, limit: int = 5_000, *, cutoff_iso: str = None,
                        watermark_iso: str = None) -> str:
    before = f" | where {_compaction_scope(cutoff_iso, watermark_iso)}" if cutoff_iso else ""
    return f"{_q(n.index(v))}{before} | summarize c = count() by id | where c > 1 | take {int(limit)} | project id"


def copy_latest_rows_command(n: KqlNames, v: int, ids: Iterable[str], *, cutoff_iso: str, watermark_iso: str, write_id: str,
                             partitioned: bool = False) -> str:
    t = _q(n.index(v))
    key = ", cluster_key" if partitioned else ""
    return (f".set-or-append {t} <| {t} | where id in ({', '.join(s(i) for i in ids)}) "
            f"and {_compaction_scope(cutoff_iso, watermark_iso)} "
            f"| summarize arg_max(source_at, cluster_id, embedding{key}) by id "
            f"| where isnotempty(source_at) "
            f"| project id, cluster_id, embedding, indexed_at = now(){key}, source_at, write_id = {s(write_id)}")


def compaction_originals_query(table: str, ids: Iterable[str], cutoff_iso: str, watermark_iso: str, write_id: str) -> str:
    return (f"{_q(table)} | where id in ({', '.join(s(i) for i in ids)}) "
            f"and {_compaction_scope(cutoff_iso, watermark_iso)} and write_id != {s(write_id)}")


def delete_older_rows_command(table: str, ids: Iterable[str], cutoff_iso: str, watermark_iso: str, write_id: str) -> str:
    return (f".delete table {_q(table)} records <| "
            f"{compaction_originals_query(table, ids, cutoff_iso, watermark_iso, write_id)}")


def write_visibility_query(table: str, write_id: str, by_id: bool = False) -> str:
    counts = "summarize copies = count() by id" if by_id else "count"
    return f"{_q(table)} | where write_id == {s(write_id)} | {counts}"


# ---------------------------------------------------------------------------- lease (one job at a time)
def lock_acquire_command(n: KqlNames, owner: str, op: str, ttl_minutes: int) -> str:
    return (f".set-or-append {_q(n.lock)} <| print owner = {s(owner)}, op = {s(op)}, acquired_at = now(), "
            f"expires_at = now() + {int(ttl_minutes)}m, released = false")


def lock_release_command(n: KqlNames, owner: str) -> str:
    return (f".set-or-append {_q(n.lock)} <| print owner = {s(owner)}, op = 'release', acquired_at = now(), "
            f"expires_at = now(), released = true")


def lock_holder_query(n: KqlNames) -> str:
    """The live lease that committed first (ingestion order), if any."""
    return (f"{_q(n.lock)} | extend _it = ingestion_time() "
            f"| summarize arg_max(_it, released, expires_at, op), first_it = min(_it) by owner "
            f"| where not(released) and expires_at > now() | top 1 by first_it asc | project owner, op, expires_at")


# ---------------------------------------------------------------------------- misc queries
def list_sizes_query(n: KqlNames, v: int) -> str:
    return f"{_q(n.index(v))} | summarize list_size = count() by cluster_id"


def state_query(n: KqlNames) -> str:
    return (f"{_q(n.state)} | where status == 'active' | top 2 by updated_at desc nulls first"
            " | project state, status, index_version, updated_at = format_datetime(updated_at, 'yyyy-MM-ddTHH:mm:ss.fffffff')")


def write_state_command(n: KqlNames, index_version: int, status: str, state_json: str) -> str:
    return (f".set-or-append {_q(n.state)} <| print index_version = {int(index_version)}, status = {s(status)}, "
            f"updated_at = now(), state = parse_json({verbatim(state_json)})")


def log_command(n: KqlNames, action: str, version: int, details_json: str) -> str:
    return (f".set-or-append {_q(n.log)} <| print ts = now(), action = {s(action)}, index_version = {int(version)}, "
            f"details = parse_json({verbatim(details_json)})")


def centroids_query(n: KqlNames, v: int) -> str:
    return f"{_q(n.centroids(v))} | order by cluster_id asc | project centroid"


def sample_index_query(n: KqlNames, v: int, rows: int, since_iso: Optional[str] = None) -> str:
    where = f" | where indexed_at > datetime({since_iso})" if since_iso else ""
    return f"{_q(n.index(v))}{where} | sample {int(rows)} | project cluster_id, embedding"


def source_count_query(n: KqlNames, after_iso: str = None, until_iso: str = None) -> str:
    src = _q(n.source_table)
    w = []
    if after_iso:
        w.append(f"ingestion_time() > datetime({after_iso})")
    if until_iso:
        w.append(f"ingestion_time() <= datetime({until_iso})")
    where = (" | where " + " and ".join(w)) if w else ""
    return f"{src}{where} | count"


def _source_revisions() -> str:
    # Use a fixed-width UTC string to preserve Kusto's 100ns precision through Spark/Arrow.
    return """| extend source_at = format_datetime(_it, 'yyyy-MM-ddTHH:mm:ss.fffffff'), _vector = tostring(embedding)
        | summarize by id, source_at, _vector
        | summarize variants = count(), embedding = take_any(todynamic(_vector)) by id, source_at
        | summarize arg_max(source_at, embedding, variants) by id"""


def current_source_rows(table, key, fields, *, ids=None, project=False):
    """Quoted source/identifier expressions; no document payload in the revision aggregate."""
    fields = tuple(fields)
    used = set(fields)

    def alias(suffix):
        name = "fvs_rev_" + suffix
        while name in used:
            name += "_"
        used.add(name)
        return name

    left, right, at, stamp, rows, latest, unstamped, valid = map(
        alias, ("left", "key", "at", "stamp", "rows", "latest", "unstamped", "valid"))
    src = table if ids is None else f"{table} | where tostring({key}) in ({ids})"
    select = ", ".join(_q(f) for f in dict.fromkeys(fields)) + ", " if project else ""
    sourced = f"{src} | project {select}{at} = ingestion_time()" if project else f"{src} | extend {at} = ingestion_time()"
    statements = [
        f"let fvs_source_rows = {sourced};",
        f"let fvs_source_revisions = fvs_source_rows | project {right} = tostring({key}), {stamp} = {at}"
        f" | where isnotempty({right}) | summarize {rows} = count() by {right}, {stamp}"
        f" | summarize arg_max({stamp}, {rows}), {latest} = sum({rows}),"
        f" {unstamped} = sumif({rows}, isnull({stamp})) by {right};",
        f"let fvs_current = fvs_source_rows | extend {left} = tostring({key})"
        f" | join kind=inner (fvs_source_revisions) on $left.{left} == $right.{right}"
        f" | where {latest} == 1 or {unstamped} > 0 or {at} == {stamp}"
        f" | extend {valid} = {latest} == 1 or ({rows} == 1 and {unstamped} == 0)"
        f" | project-away {left}, {right}, {stamp}, {rows}, {latest}, {unstamped};",
        f"let fvs_source = fvs_current | where {valid} | project-away {valid};",
    ]
    return statements, at, valid


def current_assignments(table, probes, current, *, ids_only=False):
    """Only sidecar assignments attested by the live source revision (id, revision)."""
    cols = "cluster_id" if ids_only else "cluster_id, embedding"
    variant = "cluster_id" if ids_only else "tostring(pack_array(cluster_id, embedding))"
    # Identical replays can collapse; a conflicting assignment must not win a tie.
    return (f"{table} | join kind=leftsemi ({table} | where cluster_id in ({probes}) | project id) on id"
            f" | project id, {cols}, revision = todatetime(source_at)"
            f" | where isnotnull(revision) | join kind=leftsemi ({current}) on id, revision"
            f" | summarize take_any({cols}), variants = make_set({variant}, 2) by id, revision"
            f" | where array_length(variants) == 1 | where cluster_id in ({probes})")


def source_rows_query(n: KqlNames, after_iso: str = None, until_iso: str = None,
                      sample_rows: int = None) -> str:
    src, idc, vc = _q(n.source_table), _q(n.id_column), _q(n.vector_column)
    w = []
    if after_iso:
        w.append(f"_it > datetime({after_iso})")
    if until_iso:
        w.append(f"_it <= datetime({until_iso})")
    source = f"{src} | where isnotempty({vc})"
    projected = f"{source} | project id = tostring({idc}), embedding = todynamic({vc}), _it = ingestion_time()"
    if sample_rows is None:
        # Return at most one timestamp error, with no vector payload. Keep the revision scan separate.
        missing = (f"{source} | where isnull(ingestion_time()) | take 1 "
                   f"| project id = tostring({idc}), embedding = dynamic(null), source_at = '', variants = 1L")
        valid = " and ".join(["isnotnull(_it)", *w])
        return (f"let missing_timestamp = {missing};\n"
                f"union missing_timestamp, ({projected} | where {valid} {_source_revisions()})")
    window = f" | where isnull(_it) or ({' and '.join(w)})" if w else ""
    sample = f" | sample {int(sample_rows)}" if sample_rows else ""
    return f"{projected}{window}{sample} | project id, embedding"
