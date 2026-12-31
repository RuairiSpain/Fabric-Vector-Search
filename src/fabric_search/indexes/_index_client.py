"""SearchIndexClient: creates indexes, builds their documents, and manages everything stored next to them."""
from __future__ import annotations

import json
import time
import uuid
import warnings
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union

from .._engines.kql import (q, registry_get, registry_history, registry_put,
                            registry_setup, s)
from .._engines.kusto import KustoConnection
from .._http import HttpPipeline
from ..exceptions import (HttpResponseError, ResourceExistsError, ResourceNotFoundError,
                          missing_table)
from ..identity import FABRIC_API_SCOPE, auth_headers, wrap
from ..models import AnalyzedToken, IndexBuildResult, IndexStatistics
from .models import (AzureOpenAIVectorizer, PythonSkill, SearchIndex, SensitivityLabel, SynonymMap, _choice, _Model,
                     kql_type)

MAPPING_NAME = "FvsJsonMapping"
BUILD_KIND, CLAIM_KIND = "indexBuild", "indexBuildClaim"
BUILD_CLAIM_MINUTES = 240


def validate_index(index: SearchIndex) -> None:
    from .._query.analysis import build_analyzer
    from .._security.encryption import encrypted_fields
    from .._query.quantization import spec_for
    index.permission_fields()
    key = index.key_field
    if key.type != "Edm.String":
        raise ValueError("the key field must be Edm.String")
    for sp in index.scoring_profiles or []:
        for fn in sp.functions or []:
            _leaf(index, fn.field_name)
        for name in sp.text_weights or {}:
            if name not in index.searchable_fields():
                raise ValueError(f"scoring profile {sp.name}: text weight field {name} is not searchable")
    if index.default_scoring_profile:
        index.scoring_profile(index.default_scoring_profile)
    for sg in index.suggesters or []:
        for f in sg.source_fields:
            if f not in index.searchable_fields():
                raise ValueError(f"suggester {sg.name}: source field {f} must be searchable")
    for f in _walk(index.fields):
        for a in (f.analyzer_name, f.search_analyzer_name, f.index_analyzer_name):
            if a is not None:
                build_analyzer(a, index)           # raises for unknown analyzers
        if f.is_vector:
            if f.type not in ("Collection(Edm.Single)", "Collection(Edm.Half)", "Collection(Edm.Double)",
                              "Collection(Edm.SByte)"):
                raise ValueError(f"vector field {f.name} must be Collection(Edm.Single)")
            if not 2 <= int(f.vector_search_dimensions) <= 4096:
                raise ValueError(f"vector field {f.name}: dimensions must be 2..4096")
            profile = index.vector_profile(f)
            spec = spec_for(profile.compression)
            if spec is not None and spec.truncate and not 2 <= spec.truncate < int(f.vector_search_dimensions):
                raise ValueError(f"truncate_dimensions must be between 2 and {f.vector_search_dimensions - 1}")
            if spec and (profile.metric == "euclidean" or spec.kind == "binary" and profile.metric != "cosine"):
                raise ValueError(f"{f.name}: compression does not support {profile.metric}")
        elif not f.fields:
            kql_type(f.type)
    if index.sensitivity_label_field:
        _leaf(index, index.sensitivity_label_field)
    encrypted_fields(index)
    for cfg in index.semantic_configurations or []:
        for name in cfg.field_names():
            index.field(name)
    if index.default_semantic_configuration and index.semantic_configuration() is None:
        raise ValueError(f"unknown semantic configuration {index.default_semantic_configuration!r}")
    if index.data_source is not None:
        from .._ingest.build import check_data_source
        check_data_source(index)


def _walk(fields):
    for f in fields:
        yield f
        if f.fields:
            yield from _walk(f.fields)


def _leaf(index, path: str):
    from .._query.odata import resolve
    try:
        return resolve(index, path.split("/"))
    except (KeyError, ValueError):
        raise ValueError(f"unknown field {path}") from None


def create_commands(index: SearchIndex, existing: Optional[set], *, table: Optional[str] = None,
                    mark: Optional[str] = None) -> List[str]:
    """existing: the columns of the table, or None when there is no table yet. mark: docstring that shows that
    the SDK owns the table, so that it may add columns to it and replace it."""
    from .._security.encryption import encrypted_fields
    from .._engines.engine import hidden_columns
    T = q(table or index.table)
    enc = set(encrypted_fields(index))
    cmds = []
    hidden = hidden_columns(index)
    if existing is None:
        cols = ", ".join([f"{q(f.name)}:{'string' if f.name in enc else kql_type(f.type)}" for f in index.fields]
                         + [f"{q(c)}:{t}" for c, t in hidden])
        cmds.append(f".create-merge table {T} ({cols})")
        for f in index.vector_fields():
            cmds.append(f".alter column {T}.{q(f.name)} policy encoding type='Vector16'")
        if mark:
            cmds.append(f".alter table {T} docstring {s(mark)}")
    else:
        extra = [(c, t) for c, t in hidden if c not in existing]
        if mark:
            extra += [(f.name, "string" if f.name in enc else kql_type(f.type)) for f in index.fields
                      if f.name not in existing]
        if extra:
            cmds.append(f".create-merge table {T} ({', '.join(f'{q(c)}:{t}' for c, t in extra)})")
    mapping = [{"column": f.name, "Properties": {"Path": f"$['{f.name}']"}} for f in index.fields] + \
              [{"column": c, "Properties": {"Path": f"$['{c}']"}} for c, _ in hidden]
    mj = json.dumps(mapping, separators=(",", ":")).replace("'", "\\'")
    cmds.append(f".create-or-alter table {T} ingestion json mapping {s(MAPPING_NAME)} '{mj}'")
    cmds.append(f".alter-merge table {T} policy streamingingestion enable")
    return cmds


class _Registry:
    def __init__(self, conn: KustoConnection):
        self.conn = conn
        self._ready = False

    def _setup(self):
        if not self._ready:
            self.conn.mgmt(registry_setup())
            self._ready = True

    def put(self, kind: str, name: str, definition: dict, deleted: bool = False, *,
            etag: Optional[str] = None) -> str:
        self._setup()
        etag = etag or ('"' + uuid.uuid4().hex + '"')
        self.conn.mgmt(registry_put(kind, name, definition, etag, deleted))
        return etag

    def get(self, kind: str, name: Optional[str] = None) -> List[dict]:
        rows = self.conn.query(registry_get(kind, name))[0]
        out = []
        for r in rows:
            d = r["definition"]
            out.append({"name": r["name"], "etag": r.get("etag"), "definition": json.loads(d) if isinstance(d, str) else d})
        return out

    def history(self, kind: str, name: str) -> List[dict]:
        """Every row for kind/name in the order the Eventhouse committed them (ingestion time)."""
        rows = self.conn.query(registry_history(kind, name))[0]
        return [{"name": r["name"], "etag": r.get("etag"),
                 "definition": json.loads(r["definition"]) if isinstance(r["definition"], str) else r["definition"]}
                for r in rows]

    def one(self, kind: str, name: str):
        rows = self.get(kind, name)
        if not rows:
            raise ResourceNotFoundError(f"{kind} {name!r} not found", status_code=404)
        obj = self.index(rows[0]) if kind == "index" else self.model(kind, rows[0])
        if kind == "index" and obj.name != name:
            raise ValueError("index definition does not match the requested resource")
        if hasattr(obj, "e_tag"):
            obj.e_tag = rows[0]["etag"]
        return obj

    @staticmethod
    def index(row):
        idx = SearchIndex.from_json(row["definition"])
        if idx.name != row["name"]:
            raise ValueError("index definition does not match its registry resource")
        idx.e_tag = row["etag"]
        return idx

    @staticmethod
    def model(kind, row):
        d = row["definition"]
        if kind == "knowledgeBase":
            from .._legacy import upgrade_knowledge_base
            d = upgrade_knowledge_base(d)
        return _Model.from_dict(d)

    def all(self, kind: str) -> list:
        return [self.model(kind, r) for r in self.get(kind)]


def _conn(endpoint, credential, database, audience, transport, retry_total, connection_timeout, connection):
    if connection is not None:
        return connection
    if not database:
        raise ValueError("database= is required (the KQL database that holds the indexes)")
    http = HttpPipeline(timeout=connection_timeout, retries=retry_total, transport=transport)
    return KustoConnection(endpoint, database, wrap(credential), http, audience)


def _changed_contents(old: SearchIndex, new: SearchIndex) -> List[str]:
    """Changes that make the documents already in the table wrong for the new definition."""
    from .._engines.engine import hidden_columns
    out = []
    if old.key_field.name != new.key_field.name:
        out.append("key field")
    was = {f.name: f for f in old.fields}
    for f in new.fields:
        o = was.get(f.name)
        if o is None:
            continue
        if o.type != f.type or o.vector_search_dimensions != f.vector_search_dimensions:
            out.append(f"type of {f.name}")
        elif f.is_vector:
            a, b = old.vector_profile(o), new.vector_profile(f)
            if a.metric != b.metric:
                out.append(f"metric of {f.name}")
            if a.compression != b.compression:
                out.append(f"compression of {f.name}")
            if all(isinstance(p.vectorizer, AzureOpenAIVectorizer) for p in (a, b)) and any(
                    getattr(a.vectorizer, n) != getattr(b.vectorizer, n) for n in ("deployment", "model", "dimensions")):
                out.append(f"embedding model of {f.name}")
        elif (o.index_analyzer_name or o.analyzer_name) != (f.index_analyzer_name or f.analyzer_name):
            out.append(f"analyzer of {f.name}")
    if set(hidden_columns(new)) - set(hidden_columns(old)) and not out:
        out.append("text analysis")
    if (old.encryption_key is None) != (new.encryption_key is None):
        out.append("encryption")
    return out


def _min_rows_for_index() -> int:
    from .._indexing.config import IndexConfig  # its package imports NumPy
    return IndexConfig().min_rows_for_index


class SearchIndexClient:
    """Creates and manages the indexes of one KQL database.

        client = SearchIndexClient("https://<eventhouse>.kusto.fabric.microsoft.com", DefaultAzureCredential(),
                                   database="VectorsDB")
        client.create_index(index)              # a SearchIndex with a data_source
        client.build_index("docs")              # reads the source, embeds, and replaces the documents at once

    embedder                     fn(texts, skill) -> vectors, in place of Azure OpenAI
    delta_reader                 fn(workspace, lakehouse, table) -> records, in place of Spark or deltalake
    allowed_skill_destinations   {"https://host": resource id or None}: endpoints a WebApiSkill may call
    key_wrapper, allow_key_initialization    for encrypted fields; see the security guide
    api_endpoint          for begin_build_index()"""

    def __init__(self, endpoint: str, credential=None, *, database: Optional[str] = None,
                 audience: Optional[str] = None, transport: Optional[Callable] = None, retry_total: int = 3,
                 connection_timeout: float = 30.0, key_wrapper=None, allow_key_initialization: bool = False,
                 embedder: Optional[Callable] = None, delta_reader: Optional[Callable] = None,
                 embedding_cache=None, allowed_skill_destinations: Optional[Dict[str, Optional[str]]] = None,
                 api_endpoint: str = "https://api.fabric.microsoft.com", _connection=None):
        self._endpoint, self._credential = endpoint, credential
        self._search_options = dict(database=database, audience=audience, transport=transport,
                                    retry_total=retry_total, connection_timeout=connection_timeout,
                                    key_wrapper=key_wrapper)
        self._conn = _conn(endpoint, credential, database, audience, transport, retry_total, connection_timeout,
                           _connection)
        self._owns_connection = _connection is None
        self._reg = _Registry(self._conn)
        self._key_wrapper, self._allow_key_initialization = key_wrapper, allow_key_initialization
        self._embedder, self._delta_reader, self._embedding_cache = embedder, delta_reader, embedding_cache
        self._skill_destinations = dict(allowed_skill_destinations or {})
        self._api = api_endpoint.rstrip("/")
        self._cred = wrap(credential)
        self._http = getattr(self._conn, "http", None) or HttpPipeline(transport=transport)

    @classmethod
    def from_environment(cls, credential=None, **kwargs) -> "SearchIndexClient":
        """Endpoint, database and credential from the FVS_* environment variables."""
        from .._setup import connection_settings
        return cls(**connection_settings(credential=credential), **kwargs)

    @classmethod
    def from_alias(cls, alias: str, *, aliases_file: Optional[str] = None, credential=None,
                   **kwargs) -> "SearchIndexClient":
        """The database that an alias names."""
        from .._setup import connection_settings
        return cls(**connection_settings(alias, aliases_file, credential), **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        if self._owns_connection:
            self._http.close()

    # ------------------------------------------------------------------ indexes
    def _columns(self, table: str) -> Optional[set]:
        try:
            rows = self._conn.query(f"{q(table)} | getschema | project ColumnName")[0]
            return {r["ColumnName"] for r in rows}
        except HttpResponseError as e:
            if missing_table(e, table):
                return None
            raise

    def _owned(self, table: str) -> bool:
        from .._ingest.build import TABLE_MARK
        rows = self._conn.mgmt(f".show tables | where TableName == {s(table)} | project DocString")[0]
        return bool(rows) and str(rows[0].get("DocString") or "").startswith(TABLE_MARK)

    def _save(self, index: SearchIndex, *, create: bool, allow_downtime: bool = False) -> SearchIndex:
        from .._ingest.build import TABLE_MARK
        from .._query.analysis import validate_analyzer_columns

        validate_index(index)
        validate_analyzer_columns(index)
        self._reg._setup()
        saved = self._reg.get("index", index.name)
        if create and saved:
            raise ResourceExistsError(f"index {index.name!r} already exists", status_code=409)
        for f in index.fields:
            for n in (f.synonym_map_names or []):
                if not self._reg.get("synonymMap", n):
                    raise ValueError(f"field {f.name} uses synonym map {n!r}; create it first (create_synonym_map)")
        cols = self._columns(index.table)
        if saved and cols is not None and not allow_downtime:
            changed = _changed_contents(self._reg.index(saved[0]), index)
            if changed and self._conn.query(f"{q(index.table)} | take 1 | count")[0][0]["Count"]:
                raise ValueError(f"the documents of {index.name!r} do not fit this definition (changed: "
                                 f"{', '.join(changed)}). Create an index with another name and switch to it when it "
                                 "is built, or pass allow_index_downtime=True and run build_index(); searches are "
                                 "wrong until that build ends.")
        owned = cols is None or self._owned(index.table)
        if cols is not None and not owned:
            missing = [f.name for f in index.fields if f.name not in cols]
            if missing:
                raise ValueError(f"table {index.table} exists but lacks the columns {missing}. The SDK does not change "
                                 "a table that it did not create: add the columns or set source_table to another table.")
        for c in create_commands(index, cols, mark=TABLE_MARK if owned else None):
            self._conn.mgmt(c)
        d = index.to_json()
        d.pop("e_tag", None)
        index.e_tag = self._reg.put("index", index.name, d)
        return index

    def create_index(self, index: SearchIndex) -> SearchIndex:
        return self._save(index, create=True)

    def create_or_update_index(self, index: SearchIndex, *, allow_index_downtime: bool = False) -> SearchIndex:
        """allow_index_downtime: accept a definition that needs every document to be built again (another
        embedding model, field type, metric, analyzer). Searches are wrong until build_index() ends."""
        return self._save(index, create=False, allow_downtime=allow_index_downtime)

    def get_index(self, name: str) -> SearchIndex:
        return self._reg.one("index", name)

    def list_indexes(self) -> Iterator[SearchIndex]:
        for r in self._reg.get("index"):
            yield self._reg.index(r)

    def list_index_names(self) -> Iterator[str]:
        for r in self._reg.get("index"):
            yield r["name"]

    def delete_index(self, index: Union[str, SearchIndex]) -> None:
        """Remove the definition. The tables with the documents and vectors stay; drop them in the database."""
        name = index if isinstance(index, str) else index.name
        self._reg.put("index", name, self.get_index(name).to_json(), deleted=True)

    def create_index_from_table(self, table: str, *, key: str, text: str, title: Optional[str] = None,
                                filters: Sequence[str] = (), columns: Sequence[str] = (),
                                searchable: Sequence[str] = (), index_name: Optional[str] = None, options=None,
                                allow_index_downtime: bool = False) -> SearchIndex:
        """Create (or update) an index over a Lakehouse or Eventhouse table from its column names. Then run
        build_index(index.name). The table itself is never changed.

        key        the unique id column            text     the column to embed and search
        title      searched and used for ranking   filters  columns to filter, sort and count
        columns    returned only                   searchable  more columns for keyword search
        options    dict, JSON text or .json file with the settings of docs/search/09-configuration.md (chunking, embedding, ...)"""
        from .._setup import index_from_table
        index = index_from_table(self._conn, table, key=key, text=text, title=title, filters=filters,
                                 columns=columns, searchable=searchable, index_name=index_name, options=options)
        return self.create_or_update_index(index, allow_index_downtime=allow_index_downtime)

    def create_index_from_alias(self, alias: str, *, aliases_file: Optional[str] = None,
                                allow_index_downtime: bool = False) -> SearchIndex:
        """create_index_from_table() with the settings of an alias."""
        from .._setup import alias_index_arguments
        return self.create_index_from_table(**alias_index_arguments(alias, aliases_file),
                                            allow_index_downtime=allow_index_downtime)

    def get_index_statistics(self, index_name: str) -> IndexStatistics:
        idx = self.get_index(index_name)
        count = int(self._conn.query(f"{q(idx.table)} | count")[0][0]["Count"])

        def size(table):
            try:
                det = self._conn.mgmt(f".show table {q(table)} details")[0][0]
                return int(det.get("TotalOriginalSize") or det.get("TotalExtentSize") or 0)
            except (HttpResponseError, IndexError, KeyError):
                return 0
        return IndexStatistics(document_count=count, storage_size=size(idx.table),
                               vector_index_size=sum(size(t) for t in self._vector_tables(idx)))

    def _vector_tables(self, idx: SearchIndex) -> List[str]:
        """The index and centroid tables of every version of the vector indexes."""
        import re
        from .._engines.engine import EventhouseEngine
        engine, out = EventhouseEngine(self._conn), []
        for f in idx.vector_fields():
            prefix = engine.names(idx, f.name).prefix
            rows = self._conn.mgmt(f".show tables | where TableName startswith {s(prefix)} | project TableName")[0]
            out += [r["TableName"] for r in rows
                    if re.fullmatch(re.escape(prefix) + r"(Index_v\d+|Centroids_v\d+|Log)", r["TableName"])]
        return out

    def analyze_text(self, index_name: str, text: str, *, analyzer_name: Optional[str] = None,
                     field_name: Optional[str] = None) -> List[AnalyzedToken]:
        """The terms that indexing makes of text, with an analyzer (built-in or of the index) or as a field does."""
        from .._query.analysis import build_analyzer, field_analyzers
        idx = self.get_index(index_name)
        an = field_analyzers(idx, idx.field(field_name))[0] if field_name else build_analyzer(analyzer_name, idx)
        return [AnalyzedToken(token=t, start_offset=a, end_offset=b, position=p) for t, a, b, p in an.analyze(text)]

    def get_search_client(self, index_name: str, **kwargs):
        """A SearchClient with the connection settings of this client."""
        from .._search_client import SearchClient
        return SearchClient(self._endpoint, index_name, self._credential, **{**self._search_options, **kwargs})

    # ------------------------------------------------------------------ building the documents
    @contextmanager
    def _claim_build(self, name: str):
        """One build per index at a time, also across machines: the claim that the database stored first wins."""
        owner, now = uuid.uuid4().hex, datetime.now(timezone.utc)

        def put(released: bool):
            self._reg.put(CLAIM_KIND, name, {"owner": owner, "released": released, "expires_at":
                                             (now + timedelta(minutes=BUILD_CLAIM_MINUTES)).isoformat()})
        put(False)
        first = self._running_build(name)
        if first != owner:
            put(True)
            raise RuntimeError(f"another build of index {name!r} is running. Wait for it to finish, or for its claim "
                               f"to expire {BUILD_CLAIM_MINUTES} minutes after it started.")
        try:
            yield
        finally:
            put(True)

    def _running_build(self, name: str) -> Optional[str]:
        latest: Dict[str, dict] = {}
        for r in self._reg.history(CLAIM_KIND, name):
            latest[r["definition"].get("owner")] = r["definition"]      # keeps the order of the first claims
        for owner, d in latest.items():
            if not d.get("released") and datetime.fromisoformat(d["expires_at"]) > datetime.now(timezone.utc):
                return owner
        return None

    def build_index(self, index_name: str, *, skills: Sequence[PythonSkill] = (), records=None,
                    train: str = "auto", reuse_embeddings: bool = True, allow_empty: bool = False) -> IndexBuildResult:
        """Read the whole data source, prepare and embed the documents, and replace the index in one step.
        Searches see the previous documents until then, and a build that fails changes nothing.

        skills             the functions of the @skill steps in the data source
        records            the rows of an "inline" data source
        train              "auto": train the vector index when a Spark session is active; "always"; "never".
                           Without a trained index, searches compare every vector (exact results, slower).
        reuse_embeddings   False sends all text to the embedding model again
        allow_empty        accept a source without rows and empty the index"""
        from .._engines.engine import EventhouseEngine
        from .._ingest.build import EventhouseTarget, check_data_source, result_record, run_build
        from .._ingest.embedding_cache import KustoEmbeddingCache, cache_table
        from .._ingest.reader import Reader
        from .._ingest.skills import SkillRunner
        _choice("train", train, ("auto", "always", "never"))
        index = self.get_index(index_name)
        check_data_source(index)
        ds = index.data_source
        if records is not None:
            if ds.kind != "inline":
                raise ValueError("records= is for an inline data source")
            ds._records = records
        if train == "always" and self._spark() is None:
            raise RuntimeError('train="always" needs a Spark session (run in a Fabric notebook)')
        cache = self._embedding_cache
        if cache is None and ds.reuse_embeddings and any(sk.kind == "embedding" for sk in ds.skills or ()):
            cache = KustoEmbeddingCache(self._conn, cache_table(index_name))
        runner = SkillRunner(self._http, self._cred, ds.skills or (), functions=skills, embedder=self._embedder,
                             cache=cache, read_cache=reuse_embeddings, allowed_destinations=self._skill_destinations)
        mapping = next((m for m in ds.field_mappings or () if m.target == index.key_field.name), None)
        key_column = mapping.source if mapping else index.key_field.name
        reader = Reader(ds, self._http, self._cred, kusto_factory=self._source_connection,
                        delta_reader=self._delta_reader, key_column=key_column)
        with self._claim_build(index_name):
            cipher = EventhouseEngine(self._conn, key_wrapper=self._key_wrapper,
                                      allow_key_initialization=self._allow_key_initialization).cipher(index)
            target = EventhouseTarget(self._conn, index, cipher, lambda: self.get_index(index_name).e_tag)
            result = run_build(index, reader, runner, target, cache=cache, allow_empty=allow_empty)
            if result.status == "success":
                result.vector_index = self._train(index, train, result.document_count)
            self._reg.put(BUILD_KIND, index_name, result_record(result))
        return result

    def _source_connection(self, endpoint: Optional[str], database: Optional[str]):
        if endpoint is None and database is None:
            return self._conn
        return KustoConnection(endpoint or self._endpoint, database or self._conn.db, self._cred, self._http)

    @staticmethod
    def _spark():
        from .._ingest.reader import active_spark
        return active_spark()

    def _train(self, index: SearchIndex, train: str, rows: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for f in index.vector_fields():
            profile = index.vector_profile(f)
            if train == "never":
                out[f.name] = {"status": "skipped", "reason": "train='never'"}
            elif profile.exhaustive or profile.metric == "dotProduct" or \
                    profile.compression and profile.compression.discard_originals:
                out[f.name] = {"status": "skipped", "reason": "this vector profile always compares every vector"}
            elif self._spark() is None:
                out[f.name] = {"status": "skipped", "reason": "no Spark session; searches compare every vector until "
                                                              "build_index() runs in a Fabric notebook"}
            elif train == "auto" and rows < _min_rows_for_index():
                out[f.name] = {"status": "skipped", "reason": f"{rows} rows is below {_min_rows_for_index()}: exact "
                                                              "search is used and needs no vector index"}
            else:
                try:
                    state = self.get_vector_index_manager(index.name, f.name).full_index(reason="build_index")
                    out[f.name] = {"status": "trained", "index_version": state.index_version, "nlist": state.nlist}
                except Exception as e:  # noqa: BLE001 - the documents are in place and searches are exact
                    out[f.name] = {"status": "failed", "reason": f"{type(e).__name__}: {e}"}
                    warnings.warn(f"the vector index of {index.name}.{f.name} was not trained: {e}", RuntimeWarning)
        return out

    def get_vector_index_manager(self, index_name: str, field_name: Optional[str] = None, *, policy=None, spark=None):
        """The VectorIndexManager that trains and maintains the approximate vector index of a field.
        policy: a ReindexPolicy with the thresholds for automatic retraining. Needs Spark."""
        from .._destinations import approved_kusto_hosts
        from .._engines.engine import EventhouseEngine
        from .._indexing import IndexConfig, ReindexPolicy
        from .._indexing.manager import VectorIndexManager
        from .._indexing.stores.eventhouse import EventhouseStore
        from ..identity import KUSTO_SCOPE
        spark = spark or self._spark()
        if spark is None:
            raise RuntimeError("training a vector index needs a Spark session (run in a Fabric notebook)")
        idx = self.get_index(index_name)
        fields = idx.vector_fields()
        f = idx.field(field_name) if field_name else fields[0] if fields else None
        if f is None or not f.is_vector:
            raise ValueError("the index has no such vector field")
        profile = idx.vector_profile(f)
        generic = self._conn.scope == KUSTO_SCOPE
        store = EventhouseStore(spark, self._conn.uri, self._conn.db, idx.table, idx.key_field.name, f.name,
                                metric=profile.metric, trusted_hosts=approved_kusto_hosts(),
                                token_audience="kusto" if generic else None, allow_generic_kusto_audience=generic,
                                token_provider=lambda: self._cred.token(self._conn.scope))
        store.names.prefix = EventhouseEngine(self._conn).names(idx, f.name).prefix
        store.setup()
        config = IndexConfig(metric=profile.metric, build_effort=profile.build_effort or "balanced",
                             search_effort=profile.search_effort or "balanced", warm_start=True)
        return VectorIndexManager(store, config, policy or ReindexPolicy())

    def begin_build_index(self, index_name: str, *, workspace_id: str, item_id: str, job_type: str = "RunNotebook",
                          parameters: Optional[Dict[str, Any]] = None) -> "IndexBuildPoller":
        """Start a Fabric job (a notebook or pipeline that calls build_index) and return a poller. The notebook
        receives index_name and parameters. The credential needs permission to run the item."""
        self.get_index(index_name)
        params = {"index_name": index_name, **(parameters or {})}
        body = {"executionData": {"parameters": {k: {"value": str(v), "type": "string"} for k, v in params.items()}}}
        url = f"{self._api}/v1/workspaces/{workspace_id}/items/{item_id}/jobs/instances"
        r = self._http.send("POST", f"{url}?jobType={job_type}", auth_headers(self._cred, FABRIC_API_SCOPE),
                            json_body=body, retryable=False)
        job_id = r.headers.get("location", "").rstrip("/").rsplit("/", 1)[-1]
        if not job_id:
            raise HttpResponseError("Fabric did not return the id of the job", status_code=502)
        return IndexBuildPoller(self, index_name, f"{url}/{job_id}", job_id)

    def get_index_status(self, index_name: str) -> Dict[str, Any]:
        """{"document_count", "build_running", "last_build", "vector_indexes": {field: state or None}}"""
        from .._engines.engine import EventhouseEngine
        idx, engine = self.get_index(index_name), EventhouseEngine(self._conn)
        last = self._reg.get(BUILD_KIND, index_name)
        states = {}
        for f in idx.vector_fields():
            st = engine.state(idx, f.name)
            states[f.name] = {k: st.get(k) for k in ("index_version", "nlist", "nprobe", "watermark", "built_at",
                                                     "row_count", "metric")} if st else None
        return {"document_count": engine.document_count(idx), "build_running": self._running_build(index_name) is not None,
                "last_build": IndexBuildResult(**last[0]["definition"]) if last else None, "vector_indexes": states}

    # ------------------------------------------------------------------ synonym maps
    def create_synonym_map(self, synonym_map: SynonymMap) -> SynonymMap:
        self._reg._setup()
        if self._reg.get("synonymMap", synonym_map.name):
            raise ResourceExistsError(f"synonym map {synonym_map.name!r} already exists", status_code=409)
        return self.create_or_update_synonym_map(synonym_map)

    def create_or_update_synonym_map(self, synonym_map: SynonymMap) -> SynonymMap:
        from .._query.analysis import Synonyms
        Synonyms.parse(synonym_map.synonyms)          # validates the rules
        return self._store("synonymMap", synonym_map)

    def get_synonym_map(self, name: str) -> SynonymMap:
        return self._reg.one("synonymMap", name)

    def list_synonym_maps(self) -> List[SynonymMap]:
        return self._reg.all("synonymMap")

    def delete_synonym_map(self, name: str) -> None:
        self._remove("synonymMap", name)

    def _store(self, kind, obj):
        d = obj.as_dict()
        d.pop("e_tag", None)
        obj.e_tag = self._reg.put(kind, obj.name, d)
        return obj

    def _remove(self, kind, name):
        name = getattr(name, "name", name)
        self._reg.put(kind, name, self._reg.one(kind, name).as_dict(), deleted=True)

    # ------------------------------------------------------------------ security
    def set_sensitivity_labels(self, labels: Sequence[SensitivityLabel]) -> None:
        """Who may read documents with each label. With row-level security, run enable_row_level_security()
        again afterwards."""
        for l in labels:
            self._reg.put("sensitivityLabel", l.label_id, l.as_dict())

    def list_sensitivity_labels(self) -> List[SensitivityLabel]:
        return self._reg.all("sensitivityLabel")

    def enable_row_level_security(self, index_name: str, *, full_access_ids: Sequence[str] = ()) -> List[str]:
        """Make Eventhouse enforce the permission fields and sensitivity labels of an index, for every tool that
        queries the database. Returns the commands that ran.

        full_access_ids: object ids of the identities that keep reading everything: the ones that build the
        index, and agents or services that search with user_id=. The identity of this client is always included.
        Everybody else, database admins too, sees only the documents they may read, and cannot read the vector
        index tables. Run it again when documents or labels start to use new groups."""
        from .._engines.engine import EventhouseEngine
        from .._ingest.embedding_cache import cache_table
        from .._security.permissions import rls_commands
        idx, engine = self.get_index(index_name), EventhouseEngine(self._conn)
        me = engine.current_principal()
        labels = self.list_sensitivity_labels() if idx.sensitivity_label_field else []
        tables = self._vector_tables(idx)
        if self._columns(cache_table(index_name)) is not None:
            tables.append(cache_table(index_name))
        for table in tables:        # Eventhouse refuses this combination, half way through the commands
            for row in self._conn.mgmt(f".show table {q(table)} policy update")[0]:
                if any(u.get("IsEnabled") for u in json.loads(row.get("Policy") or "null") or []):
                    raise ValueError(f"table {table} has an update policy, which cannot be combined with row-level "
                                     'security: build the vector index with assign_mode="scheduled"')
        cmds = rls_commands(idx, list(dict.fromkeys([me["object_id"], *full_access_ids])),
                            engine.known_groups(idx, labels), me["tenant"], labels, tables)
        for c in cmds:
            self._conn.mgmt(c)
        return cmds

    def disable_row_level_security(self, index_name: str) -> List[str]:
        """Remove what enable_row_level_security() did."""
        from .._ingest.embedding_cache import cache_table
        from .._security.permissions import rls_functions
        idx = self.get_index(index_name)
        tables = [idx.table, *self._vector_tables(idx)]
        if self._columns(cache_table(index_name)) is not None:
            tables.append(cache_table(index_name))
        cmds = [f".delete table {q(t)} policy row_level_security" for t in tables] + \
               [f".drop function {q(fn)} ifexists" for fn in rls_functions(idx.table)]
        for c in cmds:
            self._conn.mgmt(c)
        return cmds

    def _engine_cipher(self, idx, key_wrapper=None, *, expected_key_ids=None):
        from .._engines.engine import EventhouseEngine
        eng = EventhouseEngine(self._conn, key_wrapper=key_wrapper or self._key_wrapper,
                               allow_key_initialization=self._allow_key_initialization)
        eng.pin_index(idx)
        return eng, eng.cipher(idx, expected_key_ids=expected_key_ids)

    def rotate_encryption_key(self, index_name: str, *, key_wrapper=None, expected_key_ids=None) -> None:
        """Rewrap the exact externally inventoried data-key set without changing the DEKs.

        expected_key_ids must come from this index's independent, complete recovery ledger,
        not the live registry listing. Keep historical wrapping key versions available."""
        from .._security.encryption import DataKeyMissing
        if expected_key_ids is None:
            raise DataKeyMissing("rewrap requires an authoritative expected key-ID inventory")
        idx = self.get_index(index_name)
        if not idx.encryption_key:
            raise ValueError(f"index {index_name} has no encryption_key")
        self._engine_cipher(idx, key_wrapper, expected_key_ids=expected_key_ids)[1].rewrap()

    def rotate_data_key(self, index_name: str, *, key_wrapper=None) -> str:
        """Add a new data key and use it for documents written from now on. Existing documents keep their
        key; build_index() writes every document again with the new one. Returns the id of the new key."""
        idx = self.get_index(index_name)
        if not idx.encryption_key:
            raise ValueError(f"index {index_name} has no encryption_key")
        _, cipher = self._engine_cipher(idx, key_wrapper)
        if not cipher.fields:
            raise ValueError(f"index {index_name} has no client-side encrypted fields")
        return cipher.add_data_key()

    # ------------------------------------------------------------------ knowledge sources and bases
    def create_or_update_knowledge_source(self, knowledge_source):
        if knowledge_source.kind == "searchIndex":
            self.get_index(knowledge_source.index_name)
        return self._store("knowledgeSource", knowledge_source)

    def get_knowledge_source(self, name: str):
        return self._reg.one("knowledgeSource", name)

    def list_knowledge_sources(self) -> list:
        return self._reg.all("knowledgeSource")

    def delete_knowledge_source(self, name) -> None:
        self._remove("knowledgeSource", name)

    def create_or_update_knowledge_base(self, knowledge_base):
        for name in knowledge_base.knowledge_sources:
            self.get_knowledge_source(name)
        return self._store("knowledgeBase", knowledge_base)

    def get_knowledge_base(self, name: str):
        return self._reg.one("knowledgeBase", name)

    def list_knowledge_bases(self) -> list:
        return self._reg.all("knowledgeBase")

    def delete_knowledge_base(self, name) -> None:
        self._remove("knowledgeBase", name)


class IndexBuildPoller:
    """A running Fabric job, with the methods of azure.core.polling.LROPoller."""

    _DONE = ("Completed", "Failed", "Cancelled", "Deduped")

    def __init__(self, client: SearchIndexClient, index_name: str, url: str, job_id: str, interval: float = 15.0):
        self._client, self._index_name, self._url, self.job_id, self._interval = client, index_name, url, job_id, interval
        self._job: Dict[str, Any] = {"status": "NotStarted"}

    def _refresh(self) -> str:
        if self._job.get("status") not in self._DONE:
            c = self._client
            self._job = c._http.send("GET", self._url, auth_headers(c._cred, FABRIC_API_SCOPE)).json()
        return self._job.get("status") or "Unknown"

    def status(self) -> str:
        """NotStarted, InProgress, Completed, Failed, Cancelled or Deduped (another run of the job is active)."""
        return self._refresh()

    def done(self) -> bool:
        return self._refresh() in self._DONE

    def wait(self, timeout: Optional[float] = None) -> None:
        end = None if timeout is None else time.monotonic() + timeout
        while not self.done():
            if end is not None and time.monotonic() >= end:
                return
            time.sleep(self._interval if end is None else min(self._interval, max(0.0, end - time.monotonic())))

    def result(self, timeout: Optional[float] = None) -> Optional[IndexBuildResult]:
        """Wait for the job. Returns the build it recorded, or raises when the job failed."""
        self.wait(timeout)
        status = self._job.get("status")
        if status not in self._DONE:
            raise TimeoutError(f"the job is still {status}")
        if status != "Completed":
            reason = self._job.get("failureReason") or {}
            raise RuntimeError(f"the Fabric job ended with status {status}: {reason.get('message') or 'no details'}")
        return self._client.get_index_status(self._index_name)["last_build"]
