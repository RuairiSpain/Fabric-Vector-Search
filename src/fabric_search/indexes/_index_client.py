"""SearchIndexClient and SearchIndexerClient (azure.search.documents.indexes names)."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Union  # noqa: F401

from .._capabilities import _Profiled, check_pipeline_target, require_preview
from ..exceptions import (HttpResponseError, PreviewFeatureNotAvailable, ResourceExistsError, ResourceNotFoundError,
                          missing_table)
from .._http import HttpPipeline
from .._engines.kql import (q, registry_checkpoint_query, registry_get, registry_history, registry_put,
                            registry_setup, s)
from .._engines.kusto import KustoConnection
from ..identity import FABRIC_API_SCOPE, auth_headers, wrap
from .models import (AnalyzedTokenInfo, AnalyzeResult, FabricSensitivityLabel, IndexerExecutionResult, SearchIndex,
                     SearchIndexer, SearchIndexerStatus, SynonymMap, _Model, kql_type)

MAPPING_NAME = "FvsJsonMapping"
_PIPELINE_LOCK = threading.Lock()
_PIPELINES = set()


@contextmanager
def _claim_pipeline(name):
    with _PIPELINE_LOCK:
        if name in _PIPELINES:
            raise RuntimeError("SDK indexer already running or resetting")
        _PIPELINES.add(name)
    try:
        yield
    finally:
        with _PIPELINE_LOCK:
            _PIPELINES.remove(name)


def _reject_conditions(kwargs):
    condition = kwargs.get("match_condition")
    if (getattr(condition, "name", condition) not in (None, "Unconditionally")
            or any(kwargs.get(k) is not None for k in ("etag", "if_match", "if_none_match"))
            or any(str(k).lower() in ("if-match", "if-none-match") for k in (kwargs.get("headers") or {}))):
        raise PreviewFeatureNotAvailable("conditional Eventhouse administration", 2,
                                         "The append-only registry cannot atomically check and apply an ETag.")


def _reject_table_drop(requested):
    if requested:
        raise PreviewFeatureNotAvailable("SDK physical table deletion", 2,
                                         "The SDK only removes definitions; manage physical data separately.")


def validate_index(index: SearchIndex) -> None:
    from .._query.analysis import build_analyzer
    from .._security.encryption import encrypted_fields
    from .._query.quantization import spec_for
    index.permission_fields()
    key = index.key_field
    if key.type != "Edm.String":
        raise ValueError("the key field must be Edm.String (as in Azure AI Search)")
    for sp in index.scoring_profiles or []:
        for fn in sp.functions or []:
            _leaf(index, fn.field_name)
        for name in ((sp.text_weights.weights if sp.text_weights else {}) or {}):
            if name not in index.searchable_fields():
                raise ValueError(f"scoring profile {sp.name}: text weight field {name} is not searchable")
    if index.default_scoring_profile:
        index.scoring_profile(index.default_scoring_profile)
    for sg in index.suggesters or []:
        for f in sg.source_fields:
            if f not in index.searchable_fields():
                raise ValueError(f"suggester {sg.name}: source field {f} must be searchable")
    vs = index.vector_search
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
            prof, algo, vec, comp = index.profile_for(f)
            if prof.compression_name and comp is None:
                raise ValueError(f"profile {prof.name} names an unknown compression {prof.compression_name}")
            spec = spec_for(comp)
            if spec is not None and spec.truncate and not 2 <= spec.truncate < int(f.vector_search_dimensions):
                raise ValueError(f"truncation_dimension must be between 2 and {f.vector_search_dimensions - 1}")
            if algo is None:
                raise ValueError(f"profile {prof.name} names an unknown algorithm configuration")
            m = getattr(algo.parameters.metric, "value", algo.parameters.metric)
            if m not in ("cosine", "dotProduct", "euclidean"):
                raise ValueError(f"metric {m} is not supported (cosine, dotProduct, euclidean)")
            if spec and (m == "euclidean" or spec.kind == "binary" and m != "cosine"):
                raise ValueError(f"{f.name}: compression does not support {m}")
            if prof.vectorizer_name and vec is None:
                raise ValueError(f"profile {prof.name} names an unknown vectorizer {prof.vectorizer_name}")
        elif not f.fields:
            kql_type(f.type)
    lf = index.fabric_sensitivity_label_field
    if lf:
        _leaf(index, lf)
    for name in encrypted_fields(index):
        if index.field(name).type not in ("Edm.String",) and not index.field(name).type.startswith("Collection("):
            pass   # non-string values are JSON-encoded before encryption (column type string)
    for cfg in (index.semantic_search.configurations if index.semantic_search else []):
        pf = cfg.prioritized_fields
        for sf in ([pf.title_field] if pf.title_field else []) + pf.content_fields + pf.keywords_fields:
            index.field(sf.field_name)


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


def create_commands(index: SearchIndex, table_exists: bool) -> List[str]:
    from .._security.encryption import encrypted_fields
    from .._engines.engine import hidden_columns
    T = q(index.table)
    enc = set(encrypted_fields(index))
    cmds = []
    hidden = hidden_columns(index)
    if not table_exists:
        cols = ", ".join([f"{q(f.name)}:{'string' if f.name in enc else kql_type(f.type)}" for f in index.fields]
                         + [f"{q(c)}:{t}" for c, t in hidden])
        cmds.append(f".create-merge table {T} ({cols})")
        for f in index.vector_fields():
            cmds.append(f".alter column {T}.{q(f.name)} policy encoding type='Vector16'")
    elif hidden:
        cmds.append(f".create-merge table {T} ({', '.join(f'{q(c)}:{t}' for c, t in hidden)})")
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
        if kind == "indexerState" and name is not None:
            rows = self.conn.query(registry_checkpoint_query(name),
                                   options={"queryconsistency": "strongconsistency"})[0]
            if any(r.get("deleted") is not False for r in rows):
                raise RuntimeError("SDK indexer checkpoint is deleted or ambiguous; reconcile the registry")
        else:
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
        obj = self.index(rows[0]) if kind == "index" else _Model.from_dict(rows[0]["definition"])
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


def _conn(endpoint, credential, database, audience, transport, retry_total, connection_timeout, fabric_connection):
    if fabric_connection is not None:
        return fabric_connection
    if not database:
        raise ValueError("database= is required (the KQL database that holds the indexes)")
    http = HttpPipeline(timeout=connection_timeout, retries=retry_total, transport=transport)
    return KustoConnection(endpoint, database, wrap(credential), http, audience)


class SearchIndexClient(_Profiled):
    """Create and manage indexes (and knowledge sources / bases) in an Eventhouse KQL database."""

    def __init__(self, endpoint: str, credential, *, database: Optional[str] = None, audience: Optional[str] = None,
                 transport=None, retry_total: int = 3, connection_timeout: float = 30.0, fabric_connection=None,
                 **kwargs):
        self._capture_profile()
        self._endpoint, self._credential, self._kw = endpoint, credential, dict(kwargs, database=database,
                                                                                  audience=audience, transport=transport)
        self._conn = _conn(endpoint, credential, database, audience, transport, retry_total, connection_timeout,
                           fabric_connection)
        self._owns_connection = fabric_connection is None
        self._reg = _Registry(self._conn)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        http = getattr(self._conn, "http", None)
        if self._owns_connection and http is not None:
            http.close()

    # ------------------------------------------------------------------ indexes
    def _table_exists(self, table: str) -> Optional[set]:
        try:
            rows = self._conn.query(f"{q(table)} | getschema | project ColumnName")[0]
            return {r["ColumnName"] for r in rows}
        except HttpResponseError as e:
            if missing_table(e, table):
                return None
            raise

    def _save(self, index: SearchIndex, must_not_exist: bool) -> SearchIndex:
        from .._query.analysis import validate_analyzer_columns

        validate_index(index)
        validate_analyzer_columns(index)
        self._reg._setup()
        if must_not_exist and self._reg.get("index", index.name):
            raise ResourceExistsError(f"index {index.name!r} already exists", status_code=409)
        for f in index.fields:
            for n in (f.synonym_map_names or []):
                if not self._reg.get("synonymMap", n):
                    raise ValueError(f"field {f.name} uses synonym map {n!r}; create it first (create_synonym_map)")
        cols = self._table_exists(index.table)
        if cols is not None:
            missing = [f.name for f in index.fields if f.name not in cols]
            if missing:
                raise ValueError(f"table {index.table} exists but lacks columns {missing}. The SDK never alters "
                                 f"an existing table: add the columns or point fabric_source_table elsewhere.")
        for c in create_commands(index, cols is not None):
            self._conn.mgmt(c)
        d = index.to_json()
        d.pop("e_tag", None)
        index.e_tag = self._reg.put("index", index.name, d)
        return index

    def create_index(self, index: SearchIndex, **kwargs) -> SearchIndex:
        _reject_conditions(kwargs)
        return self._save(index, must_not_exist=True)

    def create_or_update_index(self, index: SearchIndex, allow_index_downtime: Optional[bool] = None,
                               **kwargs) -> SearchIndex:
        _reject_conditions(kwargs)
        if allow_index_downtime:
            raise PreviewFeatureNotAvailable("allow_index_downtime", 2)
        return self._save(index, must_not_exist=False)

    def get_index(self, name: str, **kwargs) -> SearchIndex:
        return self._reg.one("index", name)

    def list_indexes(self, *, select: Optional[List[str]] = None, **kwargs) -> Iterator[SearchIndex]:
        for r in self._reg.get("index"):
            yield self._reg.index(r)

    def list_index_names(self, **kwargs) -> Iterator[str]:
        for r in self._reg.get("index"):
            yield r["name"]

    def delete_index(self, index: Union[str, SearchIndex], *, fabric_drop_table: bool = False, **kwargs) -> None:
        """Removes the index definition without dropping the Eventhouse table or its data."""
        _reject_conditions(kwargs)
        _reject_table_drop(fabric_drop_table)
        name = index if isinstance(index, str) else index.name
        idx = self.get_index(name)
        self._reg.put("index", name, idx.to_json(), deleted=True)

    def get_index_statistics(self, index_name: str, **kwargs) -> Dict[str, Any]:
        idx = self.get_index(index_name)
        n = int(self._conn.query(f"{q(idx.table)} | count")[0][0]["Count"])
        try:
            det = self._conn.mgmt(f".show table {q(idx.table)} details")[0][0]
            size = int(det.get("TotalOriginalSize") or det.get("TotalExtentSize") or 0)
        except (HttpResponseError, IndexError, KeyError):
            size = 0
        return {"document_count": n, "storage_size": size, "vector_index_size": 0}

    def get_service_statistics(self, **kwargs) -> Dict[str, Any]:
        return {"counters": {"index_counter": {"usage": len(list(self.list_index_names()))}}, "limits": {}}

    def analyze_text(self, index_name: str, analyze_request, **kwargs) -> AnalyzeResult:
        """Runs the analyzer exactly as indexing and querying do (built-in or the index's custom ones)."""
        from .._query.analysis import Analyzer, CHAR_FILTERS, TOKEN_FILTERS, TOKENIZERS, build_analyzer
        idx = self.get_index(index_name)
        r = analyze_request
        if r.tokenizer_name:
            an = Analyzer("adhoc", TOKENIZERS[getattr(r.tokenizer_name, "value", r.tokenizer_name)](),
                          [TOKEN_FILTERS[getattr(f, "value", f)]() for f in (r.token_filters or [])],
                          [CHAR_FILTERS[getattr(c, "value", c)]() for c in (r.char_filters or [])])
        else:
            an = build_analyzer(r.analyzer_name, idx)
        return AnalyzeResult(tokens=[AnalyzedTokenInfo(token=t, start_offset=a, end_offset=b, position=p)
                                     for t, a, b, p in an.analyze(r.text)])

    def get_search_client(self, index_name: str, **kwargs):
        from .._search_client import SearchClient
        kw = {k: v for k, v in self._kw.items() if v is not None}
        kw.update(kwargs)
        return SearchClient._from_profile(self._preview_enabled, self._endpoint, index_name, self._credential, **kw)

    # ------------------------------------------------------------------ synonym maps (tier 2)
    def create_synonym_map(self, synonym_map: SynonymMap, **kwargs) -> SynonymMap:
        _reject_conditions(kwargs)
        self._reg._setup()
        if self._reg.get("synonymMap", synonym_map.name):
            raise ResourceExistsError(f"synonym map {synonym_map.name!r} already exists", status_code=409)
        return self.create_or_update_synonym_map(synonym_map)

    def create_or_update_synonym_map(self, synonym_map: SynonymMap, **kwargs) -> SynonymMap:
        _reject_conditions(kwargs)
        from .._query.analysis import Synonyms
        Synonyms.parse(synonym_map.synonyms)          # validates the rules
        d = synonym_map.as_dict()
        d.pop("e_tag", None)
        synonym_map.e_tag = self._reg.put("synonymMap", synonym_map.name, d)
        return synonym_map

    def get_synonym_map(self, name: str, **kwargs) -> SynonymMap:
        return self._reg.one("synonymMap", name)

    def get_synonym_maps(self, **kwargs) -> List[SynonymMap]:
        return [_Model.from_dict(r["definition"]) for r in self._reg.get("synonymMap")]

    def get_synonym_map_names(self, **kwargs) -> List[str]:
        return [r["name"] for r in self._reg.get("synonymMap")]

    def delete_synonym_map(self, synonym_map, **kwargs) -> None:
        _reject_conditions(kwargs)
        name = getattr(synonym_map, "name", synonym_map)
        self._reg.put("synonymMap", name, self.get_synonym_map(name).as_dict(), deleted=True)

    # ------------------------------------------------------------------ tier 4: labels, RLS, keys
    def fabric_set_sensitivity_labels(self, labels: List[FabricSensitivityLabel], **kwargs) -> None:
        """Label policy: which principals (object ids, group ids or 'all') may read each label."""
        for l in labels:
            self._reg.put("sensitivityLabel", l.label_id, l.as_dict())

    def fabric_list_sensitivity_labels(self, **kwargs) -> List[FabricSensitivityLabel]:
        return [_Model.from_dict(r["definition"]) for r in self._reg.get("sensitivityLabel")]

    def fabric_enable_row_level_security(self, index_name: str, *, function_name: Optional[str] = None,
                                         **kwargs) -> List[str]:
        """Creates an Eventhouse row-level security policy on the index table from its userIds
        permission field(s). Returns the commands that ran."""
        from .._security.permissions import rls_commands
        cmds = rls_commands(self.get_index(index_name), function_name)
        for c in cmds:
            self._conn.mgmt(c)
        return cmds

    def _engine_cipher(self, idx, key_wrapper=None, *, expected_key_ids=None):
        from .._engines.engine import EventhouseEngine
        eng = EventhouseEngine(self._conn, key_wrapper=key_wrapper)
        eng.pin_index(idx)
        return eng, eng.cipher(idx, expected_key_ids=expected_key_ids)

    def fabric_rotate_encryption_key(self, index_name: str, *, key_wrapper=None, expected_key_ids=None,
                                     **kwargs) -> None:
        """Rewrap the exact externally inventoried data-key set without changing the DEKs.

        expected_key_ids must come from this index's independent, complete recovery ledger,
        not the live registry listing. Keep historical wrapping key versions available."""
        from .._security.encryption import DataKeyMissing
        _reject_conditions(kwargs)
        if expected_key_ids is None:
            raise DataKeyMissing("rewrap requires an authoritative expected key-ID inventory")
        idx = self.get_index(index_name)
        if not idx.encryption_key:
            raise ValueError(f"index {index_name} has no encryption_key")
        self._engine_cipher(idx, key_wrapper, expected_key_ids=expected_key_ids)[1].rewrap()

    def fabric_rotate_data_key(self, index_name: str, *, key_wrapper=None, reencrypt: bool = True,
                               retire_old_keys: bool = False, batch_size: int = 500, **kwargs) -> dict:
        """With reencrypt=False, add a new DEK for future writes; retain all historical DEKs.

        Eventhouse cannot atomically replace existing documents or fence all writers for key
        retirement. Neither operation is supported. batch_size is retained for compatibility;
        no documents are scanned and the legacy 'remaining' result field is None."""
        if reencrypt:
            raise PreviewFeatureNotAvailable("direct Eventhouse data-key re-encryption", 4,
                                             "Re-encryption requires atomic document replacement.")
        if retire_old_keys:
            raise PreviewFeatureNotAvailable("direct Eventhouse data-key retirement", 4,
                                             "Retirement requires enforceable write fencing.")
        _reject_conditions(kwargs)
        idx = self.get_index(index_name)
        if not idx.encryption_key:
            raise ValueError(f"index {index_name} has no encryption_key")
        _, cipher = self._engine_cipher(idx, key_wrapper)
        if not cipher.fields:
            raise ValueError(f"index {index_name} has no client-side encrypted fields")
        active = cipher.add_data_key()
        return {"active": active, "reencrypted": 0, "retired": [], "remaining": None}

    # ------------------------------------------------------------------ knowledge sources / bases
    def create_or_update_knowledge_source(self, knowledge_source, **kwargs):
        """searchIndex, remoteSharePoint and web sources are stored as they are; indexedOneLake and
        azureBlob sources also generate an index, a data source, a skillset (chunking + embeddings)
        and an indexer named '<source>-index' etc.; run them with SearchIndexerClient.run_indexer."""
        _reject_conditions(kwargs)
        kind = type(knowledge_source).__name__
        if kind == "SearchIndexKnowledgeSource":
            self.get_index(knowledge_source.search_index_parameters.search_index_name)
        elif kind in ("IndexedOneLakeKnowledgeSource", "AzureBlobKnowledgeSource"):
            require_preview("knowledge_sources_non_index", enabled=self._preview_enabled)
            from ..knowledgebases._sources import generate_ingestion
            gen = generate_ingestion(knowledge_source)
            self.create_or_update_index(gen["index"])
            reg = self._reg
            for k in ("data_source", "skillset", "indexer"):
                obj = gen[k]
                reg.put({"data_source": "dataSource", "skillset": "skillset", "indexer": "indexer"}[k], obj.name,
                        obj.as_dict())
            knowledge_source.fabric_generated = {k: gen[k].name for k in gen}
        elif kind not in ("RemoteSharePointKnowledgeSource", "WebKnowledgeSource"):
            raise ValueError(f"unknown knowledge source type {kind}")
        knowledge_source.e_tag = self._reg.put("knowledgeSource", knowledge_source.name, knowledge_source.as_dict())
        return knowledge_source

    def get_knowledge_source(self, name: str, **kwargs):
        return self._reg.one("knowledgeSource", name)

    def list_knowledge_sources(self, **kwargs):
        return [_Model.from_dict(r["definition"]) for r in self._reg.get("knowledgeSource")]

    def delete_knowledge_source(self, knowledge_source, **kwargs):
        _reject_conditions(kwargs)
        name = getattr(knowledge_source, "name", knowledge_source)
        self._reg.put("knowledgeSource", name, self.get_knowledge_source(name).as_dict(), deleted=True)

    def create_or_update_knowledge_base(self, knowledge_base, **kwargs):
        _reject_conditions(kwargs)
        for ref in knowledge_base.knowledge_sources:
            self.get_knowledge_source(ref.name)
        knowledge_base.e_tag = self._reg.put("knowledgeBase", knowledge_base.name, knowledge_base.as_dict())
        return knowledge_base

    def get_knowledge_base(self, name: str, **kwargs):
        return self._reg.one("knowledgeBase", name)

    def list_knowledge_bases(self, **kwargs):
        return [_Model.from_dict(r["definition"]) for r in self._reg.get("knowledgeBase")]

    def delete_knowledge_base(self, knowledge_base, **kwargs):
        _reject_conditions(kwargs)
        name = getattr(knowledge_base, "name", knowledge_base)
        self._reg.put("knowledgeBase", name, self.get_knowledge_base(name).as_dict(), deleted=True)


_JOB_STATUS = {"NotStarted": "inProgress", "InProgress": "inProgress", "Completed": "success",
               "Failed": "transientFailure", "Cancelled": "reset", "Deduped": "success"}


class SearchIndexerClient(_Profiled):
    """Indexers = Fabric notebook / pipeline jobs (the root package's full_index, incremental
    and maintain notebooks). run_indexer starts the job through the Fabric REST API with the
    client's credential (managed identity or service principal needs Contributor on the
    workspace).

    SDK pipeline indexers (data_source_name set) run in-process instead: run_indexer() reads the
    data source, runs the skillset and uploads, incrementally (see indexes/_indexer.py)."""

    def __init__(self, endpoint: str, credential, *, database: Optional[str] = None, audience: Optional[str] = None,
                 fabric_api_endpoint: str = "https://api.fabric.microsoft.com", transport=None, retry_total: int = 3,
                 connection_timeout: float = 30.0, fabric_connection=None,
                 fabric_search_client_factory=None, fabric_embedder=None, fabric_kusto_factory=None,
                 fabric_embedding_cache=None, fabric_delta_reader=None, fabric_allowed_skill_destinations=None,
                 **kwargs):
        self._capture_profile()
        self._endpoint, self._credential = endpoint, credential
        self._kw = dict(kwargs, database=database, audience=audience, transport=transport)
        self._conn = _conn(endpoint, credential, database, audience, transport, retry_total, connection_timeout,
                           fabric_connection)
        self._client_factory = fabric_search_client_factory
        self._embedder = fabric_embedder
        self._embedding_cache = fabric_embedding_cache
        self._kusto_factory = fabric_kusto_factory
        self._delta_reader = fabric_delta_reader
        self._skill_destinations = dict(fabric_allowed_skill_destinations or {})
        self._clients: Dict[str, Any] = {}
        self._reg = _Registry(self._conn)
        self._api = fabric_api_endpoint.rstrip("/")
        self._cred = wrap(credential)
        self._http = getattr(self._conn, "http", None) or HttpPipeline(transport=transport)
        self._owns_http = fabric_connection is None or getattr(self._conn, "http", None) is None
        self._last: Dict[str, str] = {}
        self._indeterminate_checkpoints = set()

    def create_or_update_indexer(self, indexer: SearchIndexer, **kwargs) -> SearchIndexer:
        _reject_conditions(kwargs)
        indexer.e_tag = self._reg.put("indexer", indexer.name, indexer.as_dict())
        return indexer

    def create_indexer(self, indexer: SearchIndexer, **kwargs) -> SearchIndexer:
        _reject_conditions(kwargs)
        self._reg._setup()
        if self._reg.get("indexer", indexer.name):
            raise ResourceExistsError(f"indexer {indexer.name!r} already exists", status_code=409)
        return self.create_or_update_indexer(indexer)

    def get_indexer(self, name: str, **kwargs) -> SearchIndexer:
        return self._reg.one("indexer", name)

    def get_indexers(self, **kwargs) -> List[SearchIndexer]:
        return [_Model.from_dict(r["definition"]) for r in self._reg.get("indexer")]

    def get_indexer_names(self, **kwargs) -> List[str]:
        return [r["name"] for r in self._reg.get("indexer")]

    def delete_indexer(self, indexer, **kwargs) -> None:
        _reject_conditions(kwargs)
        name = getattr(indexer, "name", indexer)
        self._reg.put("indexer", name, self.get_indexer(name).as_dict(), deleted=True)

    def _base(self, ix: SearchIndexer) -> str:
        return f"{self._api}/v1/workspaces/{ix.fabric_workspace_id}/items/{ix.fabric_item_id}/jobs/instances"

    # ---------------------------------------------------------------- SDK pipeline
    def _search_client(self, index_name: str):
        if index_name not in self._clients:
            if self._client_factory is not None:
                self._clients[index_name] = self._client_factory(index_name)
            else:
                from .._search_client import SearchClient
                kw = {k: v for k, v in self._kw.items() if v is not None}
                self._clients[index_name] = SearchClient._from_profile(
                    self._preview_enabled, self._endpoint, index_name, self._credential, **kw)
        return self._clients[index_name]

    def _index_def(self, name: str) -> SearchIndex:
        c = self._search_client(name)
        return c._index()

    def _kusto(self, uri: str, database: str):
        if self._kusto_factory is not None:
            return self._kusto_factory(uri, database)
        return KustoConnection(uri, database, self._cred, self._http)

    def _state(self, name: str) -> dict:
        rows = self._reg.get("indexerState", name)
        if rows and (len(rows) != 1 or rows[0]["name"] != name or not isinstance(rows[0]["definition"], dict)):
            raise RuntimeError("invalid SDK indexer checkpoint")
        return dict(rows[0]["definition"]) if rows else {}

    def _commit_indexer_state(self, name: str, state: dict) -> None:
        etag = "checkpoint-" + uuid.uuid4().hex
        expected = json.dumps(state, sort_keys=True, allow_nan=False)
        try:
            self._reg.put("indexerState", name, state, etag=etag)
        except Exception:
            pass  # A lost reply can hide a committed write; never issue a second append.
        for attempt in range(3):
            if attempt:
                time.sleep(0.05 * attempt)
            try:
                rows = self._reg.get("indexerState", name)
                if (len(rows) == 1 and rows[0]["name"] == name and rows[0]["etag"] == etag
                        and json.dumps(rows[0]["definition"], sort_keys=True, allow_nan=False) == expected):
                    return
            except Exception:
                pass
        self._indeterminate_checkpoints.add(name)
        raise RuntimeError("SDK indexer checkpoint commit is indeterminate; reconcile the registry before retrying")

    def _check_checkpoint_writes(self, name):
        if name in self._indeterminate_checkpoints:
            raise RuntimeError("SDK indexer checkpoint commit is indeterminate; reconcile before opening a new client")

    def _pipeline_inputs(self, ix, data_source=None, skillset=None):
        # Do not admit hosted or other engines without provable replacement and enumeration semantics.
        def target(name, *, projection=False):
            client = self._search_client(name)
            engine = getattr(getattr(client, "_rt", None), "engine", None)
            check_pipeline_target(engine)
            actual, index = engine.get_index(name), client._index()
            if client.index_name != name or index.to_json() != actual.to_json():
                raise ValueError("indexer target client and engine do not agree on the target schema")
            if client._rt.require_delegated or (projection and (
                    index.permission_fields() or index.fabric_sensitivity_label_field)):
                raise PreviewFeatureNotAvailable("protected SDK indexer projection targets", 2,
                                                 "Stale document enumeration must be complete.")
            definition = index.to_json()
            definition.pop("e_tag", None)
            return (name, engine._indexer_generation, definition)

        targets = [target(ix.target_index_name)]
        ds = data_source if data_source is not None else self.get_data_source_connection(ix.data_source_name)
        sk = skillset if skillset is not None else self.get_skillset(ix.skillset_name) if ix.skillset_name else None
        if not ds or ds.name != ix.data_source_name or (sk is not None and sk.name != ix.skillset_name):
            raise ValueError("indexer source or skillset does not match its configuration")
        for selector in sk.index_projection.selectors if sk and sk.index_projection else ():
            targets.append(target(selector.target_index_name, projection=True))
        if sk is not None:
            from .._ingest.indexer import SkillRunner
            SkillRunner.check_supported(sk)
        require_preview("sdk_indexer_pipeline", enabled=self._preview_enabled)

        source = ds.as_dict()
        for field in ("fabric_records", "e_tag"):
            source.pop(field, None)
        skills = sk.as_dict() if sk is not None else {}
        skills.pop("e_tag", None)
        config = ix.as_dict()
        cfg = config["parameters"].get("configuration", {}) if isinstance(config["parameters"], dict) else {}
        binding = hashlib.sha256(json.dumps(
            [source, targets, skills, config["field_mappings"], config["output_field_mappings"],
             {k: cfg.get(k) for k in ("parsing_mode", "delimited_text_delimiter", "fabric_file_last_modified_tracking",
                                    "fabric_source_generation")}],
            sort_keys=True, separators=(",", ":"), default=str,
        ).encode("utf-8")).hexdigest()
        return ds, sk, binding

    @staticmethod
    def _cache_binding(ix, binding):
        return hashlib.sha256(json.dumps([ix.name, binding, ix.as_dict().get("cache")],
                                         sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _cache_namespace(state, binding):
        gen = state.get("embedding_cache_generation")
        if ("skip_embedding_cache_reads" in state or state.get("embedding_cache_binding") != binding
                or not isinstance(gen, str)
                or len(gen) != 32 or any(c not in "0123456789abcdef" for c in gen)):
            return None
        return f"v1:{binding}:{gen}"

    def _run_pipeline(self, ix: SearchIndexer, reset: bool = False, *, data_source=None, skillset=None) -> dict:
        from .._ingest.indexer import run_indexer
        from .._ingest.embedding_cache import open_cache
        with _claim_pipeline(ix.name):
            self._check_checkpoint_writes(ix.name)
            ds, sk, binding = self._pipeline_inputs(ix, data_source, skillset)
            state = self._state(ix.name)
            if not reset and "binding" in state and state["binding"] != binding:
                raise RuntimeError("SDK indexer checkpoint binding changed; reconcile the target and explicitly reset")
            if reset or "binding" not in state:
                state.pop("tracking", None)  # legacy cursor has no verifiable source/target provenance
            state["binding"] = binding
            cache_binding = self._cache_binding(ix, binding)
            namespace = self._cache_namespace(state, cache_binding)
            state.pop("skip_embedding_cache_reads", None)
            fresh_cache = namespace is None
            if fresh_cache:
                # Never read an unproven generation (including legacy checkpoints), even if
                # the old cache happens to contain the same model/content fingerprints.
                state["embedding_cache_generation"] = uuid.uuid4().hex
                state["embedding_cache_binding"] = cache_binding
                namespace = self._cache_namespace(state, cache_binding)
            cache = open_cache(self._conn, ix, self._embedding_cache, namespace=namespace)
            rec = run_indexer(ix, ds, sk, self._index_def, self._search_client, state, self._http, self._cred,
                              kusto_factory=self._kusto, embedder=self._embedder, cache=cache,
                              delta_reader=self._delta_reader, allowed_skill_destinations=self._skill_destinations,
                              skip_cache_reads=fresh_cache)
            if self._pipeline_inputs(ix, ds, sk)[2] != binding:
                raise RuntimeError("SDK indexer checkpoint binding changed during the run; reconcile and reset")
            self._commit_indexer_state(ix.name, state)
            return rec

    def run_indexer(self, name: str, *, fabric_parameters: Optional[Dict[str, Any]] = None, **kwargs) -> Optional[str]:
        """SDK pipeline indexers run now, in-process, and return None (like the Azure SDK); see
        get_indexer_status for the result. Fabric job indexers start the job and return its id."""
        ix = self.get_indexer(name)
        if ix.data_source_name:
            if ix.is_disabled:
                raise ValueError(f"indexer {name} is disabled")
            self._run_pipeline(ix)
            return None
        params = dict(ix.parameters or {})
        params.update(fabric_parameters or {})
        body = {"executionData": {"parameters": {k: {"value": str(v), "type": "string"} for k, v in params.items()}}} \
            if params else None
        r = self._http.send("POST", f"{self._base(ix)}?jobType={ix.fabric_job_type}",
                            auth_headers(self._cred, FABRIC_API_SCOPE), json_body=body, retryable=False)
        loc = r.headers.get("location", "")
        job_id = loc.rstrip("/").rsplit("/", 1)[-1] if loc else ""
        self._last[name] = job_id
        return job_id

    def reset_indexer(self, name: str, *, fabric_clear_cache: bool = False, **kwargs) -> Optional[str]:
        """SDK pipeline: clears the change-tracking state so the next run re-reads everything. With an
        indexer cache, unchanged chunks reuse stored vectors. For SDK pipelines,
        fabric_clear_cache=True switches to a new cache generation without deleting tables.
        Fabric job: runs the job with mode=full."""
        _reject_conditions(kwargs)
        ix = self.get_indexer(name)
        if fabric_clear_cache and not ix.data_source_name:
            raise PreviewFeatureNotAvailable("SDK cache reset on Fabric job indexers", 2,
                                             "Fabric jobs manage their own cache.")
        with _claim_pipeline(name):
            if ix.data_source_name:
                self._check_checkpoint_writes(name)
                _, _, binding = self._pipeline_inputs(ix)
                st = self._state(name)
                st.pop("tracking", None)
                st["binding"] = binding
                if fabric_clear_cache:
                    st.pop("skip_embedding_cache_reads", None)
                    st["embedding_cache_generation"] = uuid.uuid4().hex
                    st["embedding_cache_binding"] = self._cache_binding(ix, binding)
                self._commit_indexer_state(name, st)
                return None
        return self.run_indexer(name, fabric_parameters={"mode": "full"})

    def get_indexer_status(self, name: str, *, fabric_job_instance_id: Optional[str] = None,
                           **kwargs) -> SearchIndexerStatus:
        ix = self.get_indexer(name)
        if ix.data_source_name:
            hist = self._state(name).get("history", [])
            res = [IndexerExecutionResult(**h) for h in hist]
            return SearchIndexerStatus(name=name, status="disabled" if ix.is_disabled else "running",
                                       last_result=res[0] if res else None, execution_history=res)
        h = auth_headers(self._cred, FABRIC_API_SCOPE)
        jid = fabric_job_instance_id or self._last.get(name)
        if jid:
            j = self._http.send("GET", f"{self._base(ix)}/{jid}", h).json()
        else:
            items = (self._http.send("GET", self._base(ix), h).json() or {}).get("value", [])
            if not items:
                return SearchIndexerStatus(name=name, status="running", last_result=None)
            j = sorted(items, key=lambda x: x.get("startTimeUtc") or "")[-1]
        fr = j.get("failureReason") or {}
        res = IndexerExecutionResult(status=_JOB_STATUS.get(j.get("status"), j.get("status", "unknown")),
                                     start_time=j.get("startTimeUtc"), end_time=j.get("endTimeUtc"),
                                     error_message=fr.get("message") if isinstance(fr, dict) else None,
                                     fabric_job_instance_id=j.get("id"))
        return SearchIndexerStatus(name=name, status="running", last_result=res)

    # ---------------------------------------------------------------- data sources and skillsets
    def _crud(kind: str, label: str):
        def create(self, obj, **kw):
            _reject_conditions(kw)
            self._reg._setup()
            if self._reg.get(kind, obj.name):
                raise ResourceExistsError(f"{label} {obj.name!r} already exists", status_code=409)
            return upsert(self, obj)

        def upsert(self, obj, **kw):
            _reject_conditions(kw)
            d = obj.as_dict()
            d.pop("e_tag", None)
            obj.e_tag = self._reg.put(kind, obj.name, d)
            return obj

        def get(self, name: str, **kw):
            return self._reg.one(kind, name)

        def get_all(self, **kw):
            return [_Model.from_dict(r["definition"]) for r in self._reg.get(kind)]

        def names(self, **kw):
            return [r["name"] for r in self._reg.get(kind)]

        def delete(self, obj, **kw):
            _reject_conditions(kw)
            name = getattr(obj, "name", obj)
            self._reg.put(kind, name, get(self, name).as_dict(), deleted=True)
        return create, upsert, get, get_all, names, delete

    (create_data_source_connection, create_or_update_data_source_connection, get_data_source_connection,
     get_data_source_connections, get_data_source_connection_names, delete_data_source_connection) = \
        _crud("dataSource", "data source")
    (create_skillset, create_or_update_skillset, get_skillset, get_skillsets, get_skillset_names,
     delete_skillset) = _crud("skillset", "skillset")
    del _crud

    def close(self):
        if self._client_factory is None:
            for client in self._clients.values():
                client.close()
        self._clients.clear()
        if self._owns_http:
            self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
