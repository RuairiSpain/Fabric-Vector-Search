"""The definition of a search index: fields, vector search, ranking, analysis, security and data source.

    index = SearchIndex(
        name="docs",
        fields=[SimpleField(name="id", type="Edm.String", key=True, filterable=True),
                SearchableField(name="title"), SearchableField(name="content"),
                VectorField(name="embedding", dimensions=1536, profile="default")],
        vector_profiles=[VectorSearchProfile(name="default", vectorizer=AzureOpenAIVectorizer(
            endpoint="https://<resource>.openai.azure.com", deployment="text-embedding-3-small"))],
        semantic_configurations=[SemanticConfiguration(
            name="default", title_field="title", content_fields=["content"], reranker=RerankerOptions(kind="feature"))])

Definitions are stored as JSON in the KQL database. Definitions written by versions before 1.0 are read too.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union


class SearchFieldDataType:
    """The type names for SearchField(type=...); plain strings work too."""

    String = "Edm.String"
    Int32 = "Edm.Int32"
    Int64 = "Edm.Int64"
    Double = "Edm.Double"
    Single = "Edm.Single"
    Boolean = "Edm.Boolean"
    DateTimeOffset = "Edm.DateTimeOffset"
    GeographyPoint = "Edm.GeographyPoint"
    ComplexType = "Edm.ComplexType"

    @staticmethod
    def Collection(typ: str) -> str:  # noqa: N802
        return f"Collection({typ})"


KQL_TYPES = {
    "Edm.String": "string", "Edm.Int32": "int", "Edm.Int64": "long", "Edm.Int16": "int", "Edm.SByte": "int",
    "Edm.Byte": "int", "Edm.Double": "real", "Edm.Single": "real", "Edm.Half": "real", "Edm.Boolean": "bool",
    "Edm.DateTimeOffset": "datetime", "Edm.GeographyPoint": "dynamic",
}
VECTOR_TYPES = ("Collection(Edm.Single)", "Collection(Edm.Half)", "Collection(Edm.Double)", "Collection(Edm.SByte)")


def kql_type(edm: str) -> str:
    return "dynamic" if edm.startswith("Collection(") or edm == "Edm.ComplexType" else KQL_TYPES[edm]


_REGISTRY: Dict[str, type] = {}


def _choice(name: str, value, allowed: Sequence[str]):
    if value not in allowed:
        raise ValueError(f"{name} must be {' | '.join(allowed)}, not {value!r}")
    return value


class _Model:
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _REGISTRY[cls.__name__] = cls

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __getattr__(self, name):
        # attributes that were None are not serialised; read them back as None
        if name.startswith("_"):
            raise AttributeError(name)
        return None

    def as_dict(self) -> Dict[str, Any]:
        def conv(v):
            if isinstance(v, _Model):
                return v.as_dict()
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            return v
        d = {"_type": type(self).__name__}
        d.update({k: conv(v) for k, v in vars(self).items() if v is not None and not k.startswith("_")})
        return d

    @staticmethod
    def from_dict(d: Any):
        if isinstance(d, list):
            return [_Model.from_dict(x) for x in d]
        if not isinstance(d, dict):
            return d
        if "_type" not in d:
            return {k: _Model.from_dict(v) for k, v in d.items()}
        if d["_type"] not in _REGISTRY:
            from .._legacy import upgrade
            d = upgrade(d)
        obj = _REGISTRY[d["_type"]].__new__(_REGISTRY[d["_type"]])
        for k, v in d.items():
            if k != "_type":
                setattr(obj, k, _Model.from_dict(v))
        return obj

    def __repr__(self):
        body = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if v is not None)
        return f"{type(self).__name__}({body})"

    def __eq__(self, other):
        return type(self) is type(other) and self.as_dict() == other.as_dict()


# ----------------------------------------------------------------------------- fields
class SearchField(_Model):
    """One field of an index. SimpleField, SearchableField, VectorField and ComplexField are shorter
    ways to make one.

    permission_filter   "userIds", "groupIds" or "rbacScope": the field lists who may read the document
    fields              sub-fields of a complex type (filter with address/city eq 'Madrid' or
                        rooms/any(r: r/rate lt 100))"""

    def __init__(self, *, name: str, type: str, key: bool = False, retrievable: bool = True,  # noqa: A002
                 searchable: bool = False, filterable: bool = False, sortable: bool = False, facetable: bool = False,
                 analyzer_name: Optional[str] = None, search_analyzer_name: Optional[str] = None,
                 index_analyzer_name: Optional[str] = None, synonym_map_names: Optional[List[str]] = None,
                 fields: Optional[List["SearchField"]] = None, vector_search_dimensions: Optional[int] = None,
                 vector_search_profile_name: Optional[str] = None, permission_filter: Optional[str] = None):
        super().__init__(name=name, type=type, key=key, retrievable=retrievable, searchable=searchable,
                         filterable=filterable, sortable=sortable, facetable=facetable, analyzer_name=analyzer_name,
                         search_analyzer_name=search_analyzer_name, index_analyzer_name=index_analyzer_name,
                         synonym_map_names=synonym_map_names, fields=fields,
                         vector_search_dimensions=vector_search_dimensions,
                         vector_search_profile_name=vector_search_profile_name, permission_filter=permission_filter)

    @property
    def is_vector(self) -> bool:
        return bool(self.vector_search_dimensions)


def SimpleField(*, name: str, type: str, **kwargs) -> SearchField:  # noqa: N802,A002
    """A field for filtering, sorting, facets or display; not searched as text."""
    return SearchField(name=name, type=type, **kwargs)


def SearchableField(*, name: str, collection: bool = False, **kwargs) -> SearchField:  # noqa: N802
    """A string field (or a collection of strings) for full-text search."""
    typ = SearchFieldDataType.String
    return SearchField(name=name, type=f"Collection({typ})" if collection else typ,
                       **{"searchable": True, **kwargs})


def VectorField(*, name: str, dimensions: int, profile: Optional[str] = None, **kwargs) -> SearchField:  # noqa: N802
    """An embedding. profile names one of the index's vector_profiles (default: the first one)."""
    return SearchField(name=name, type="Collection(Edm.Single)", vector_search_dimensions=dimensions,
                       vector_search_profile_name=profile, **{"searchable": True, **kwargs})


def ComplexField(*, name: str, fields: List[SearchField], collection: bool = False, **kwargs) -> SearchField:  # noqa: N802
    """An object (or a collection of objects) with its own sub-fields."""
    typ = SearchFieldDataType.ComplexType
    return SearchField(name=name, type=f"Collection({typ})" if collection else typ, fields=fields, **kwargs)


# ----------------------------------------------------------------------------- vector search
class AzureOpenAIVectorizer(_Model):
    """Embeds query text with an Azure OpenAI / Foundry deployment, using the client's Entra ID credential."""
    kind = "azureOpenAI"

    def __init__(self, *, endpoint: str, deployment: str, model: Optional[str] = None,
                 dimensions: Optional[int] = None, api_version: str = "2024-10-21"):
        super().__init__(endpoint=endpoint, deployment=deployment, model=model, dimensions=dimensions,
                         api_version=api_version)


class AIVisionVectorizer(_Model):
    """Azure AI Vision multimodal embeddings: text and image queries."""
    kind = "aiVision"

    def __init__(self, *, endpoint: str, model_version: str = "2023-04-15", api_version: str = "2024-02-01"):
        super().__init__(endpoint=endpoint, model_version=model_version, api_version=api_version)


class AzureMLVectorizer(_Model):
    """A Foundry / Azure Machine Learning online endpoint, for example Cohere-embed-v3-multilingual.
    resource_id is the token audience (default https://ml.azure.com)."""
    kind = "azureML"

    def __init__(self, *, url: str, resource_id: Optional[str] = None):
        super().__init__(url=url, resource_id=resource_id)


class WebApiVectorizer(_Model):
    """Your own embedding endpoint:
    POST {"values":[{"recordId":"0","data":{"text":"..."}}]} -> {"values":[{"recordId":"0","data":{"vector":[...]}}]}"""
    kind = "webApi"

    def __init__(self, *, url: str, http_headers: Optional[Dict[str, str]] = None, resource_id: Optional[str] = None):
        super().__init__(url=url, http_headers=http_headers, resource_id=resource_id)


class VectorCompression(_Model):
    """Smaller codes in a hidden column find the candidates; the original vectors then rescore them.

    kind                  "scalar" (int8, 1 byte per dimension) or "binary" (1 bit per dimension, cosine only)
    truncate_dimensions   keep only the first N dimensions (Matryoshka models such as text-embedding-3)
    rescore               score the candidates again with the original vectors
    oversampling          candidates per requested result (default 4)
    discard_originals     store only the codes; no rescoring and no exact search"""

    def __init__(self, *, kind: str = "scalar", truncate_dimensions: Optional[int] = None, rescore: bool = True,
                 oversampling: Optional[float] = None, discard_originals: bool = False):
        super().__init__(kind=_choice("compression kind", kind, ("scalar", "binary")),
                         truncate_dimensions=truncate_dimensions, rescore=bool(rescore) and not discard_originals,
                         oversampling=oversampling, discard_originals=bool(discard_originals))


class VectorSearchProfile(_Model):
    """How a vector field is compared, embedded and compressed.

    metric          "cosine" (vectors are normalised), "euclidean" or "dotProduct"
    exhaustive      compare with every row; no approximate index
    search_effort   "fast", "balanced" or "accurate": how many clusters a query reads
    build_effort    the same choice for training the clusters"""

    def __init__(self, *, name: str = "default", metric: str = "cosine", exhaustive: bool = False,
                 build_effort: str = "balanced", search_effort: str = "balanced", vectorizer: Any = None,
                 compression: Optional[VectorCompression] = None):
        efforts = ("fast", "balanced", "accurate")
        super().__init__(name=name, metric=_choice("metric", metric, ("cosine", "euclidean", "dotProduct")),
                         exhaustive=bool(exhaustive), build_effort=_choice("build_effort", build_effort, efforts),
                         search_effort=_choice("search_effort", search_effort, efforts), vectorizer=vectorizer,
                         compression=compression)


# ----------------------------------------------------------------------------- semantic ranking
class RerankerOptions(_Model):
    """The model that orders the best results again for query_type="semantic".

    kind:
      "feature"           in-process learned feature model, a few ms (feature_weights)
      "onnxCrossEncoder"  in-process ONNX cross-encoder, tens of ms (model_path, tokenizer_path)
      "azureOpenAIChat"   a chat model scores relevance 0-4 (endpoint, deployment); slowest
      "webApi"            POST {query, documents} -> {scores} (url)
      "cascade"           stages: a list of RerankerOptions, each with a smaller window
    window: how many results the model reads. cache_size / cache_ttl_seconds: score cache.
    parallel_requests: split remote calls. passage_words: shorten passages around the query words."""

    KINDS = ("azureOpenAIChat", "webApi", "feature", "onnxCrossEncoder", "cascade")

    def __init__(self, *, kind: str = "feature", window: int = 50, endpoint: Optional[str] = None,
                 deployment: Optional[str] = None, url: Optional[str] = None, api_version: str = "2024-10-21",
                 model_path: Optional[str] = None, tokenizer_path: Optional[str] = None,
                 max_length: Optional[int] = None, passage_words: Optional[int] = None,
                 batch_size: Optional[int] = None, threads: Optional[int] = None, temperature: Optional[float] = None,
                 feature_weights: Optional[dict] = None, stages: Optional[List["RerankerOptions"]] = None,
                 early_exit_margin: Optional[float] = None, early_exit_min: Optional[float] = None,
                 cache_size: Optional[int] = None, cache_ttl_seconds: Optional[float] = None,
                 parallel_requests: Optional[int] = None):
        _choice("reranker kind", kind, self.KINDS)
        if window is None or int(window) <= 0:
            raise ValueError("window must be a positive number of passages")
        if kind == "azureOpenAIChat" and (endpoint is None) != (deployment is None):
            raise ValueError("azureOpenAIChat needs both endpoint and deployment")
        if kind != "cascade" and stages:
            raise ValueError("stages are only valid for kind='cascade'")
        if kind == "onnxCrossEncoder" and not (model_path and tokenizer_path):
            raise ValueError("onnxCrossEncoder needs model_path and tokenizer_path (Lakehouse Files paths work)")
        if kind == "cascade":
            if not stages:
                raise ValueError("cascade needs stages=[RerankerOptions(...), ...]")
            ws = [s.window for s in stages]
            if ws[0] > window or ws != sorted(ws, reverse=True):
                raise ValueError("cascade stage windows must not grow and must fit inside window")
            if any(s.kind == "cascade" for s in stages):
                raise ValueError("cascades cannot be nested")
        if parallel_requests is not None and parallel_requests < 1:
            raise ValueError("parallel_requests must be >= 1")
        super().__init__(kind=kind, window=window, endpoint=endpoint, deployment=deployment, url=url,
                         api_version=api_version, model_path=model_path, tokenizer_path=tokenizer_path,
                         max_length=max_length, passage_words=passage_words, batch_size=batch_size, threads=threads,
                         temperature=temperature, feature_weights=feature_weights, stages=stages,
                         early_exit_margin=early_exit_margin, early_exit_min=early_exit_min, cache_size=cache_size,
                         cache_ttl_seconds=cache_ttl_seconds, parallel_requests=parallel_requests)


class SemanticConfiguration(_Model):
    """The fields that a reranker, captions and answers read, in order of importance."""

    def __init__(self, *, name: str = "default", title_field: Optional[str] = None,
                 content_fields: Sequence[str] = (), keywords_fields: Sequence[str] = (),
                 reranker: Optional[RerankerOptions] = None):
        super().__init__(name=name, title_field=title_field, content_fields=list(content_fields),
                         keywords_fields=list(keywords_fields), reranker=reranker)

    def field_names(self, keywords: bool = True) -> List[str]:
        return ([self.title_field] if self.title_field else []) + list(self.content_fields or []) + \
            (list(self.keywords_fields or []) if keywords else [])


# ----------------------------------------------------------------------------- scoring profiles
class ScoringFunction(_Model):
    """Raises the score of a result by its value of field_name, up to `boost` times.

    kind         needs
    "freshness"  boosting_duration ("P30D"): newer than this
    "magnitude"  boosting_range_start, boosting_range_end; boost_beyond_range
    "distance"   reference_point_parameter, boosting_distance (km)
    "tag"        tags_parameter
    The parameter names are given values at query time: scoring_parameters=["here--3.70,40.42"]."""

    NEEDS = {"freshness": ("boosting_duration",), "magnitude": ("boosting_range_start", "boosting_range_end"),
             "distance": ("reference_point_parameter", "boosting_distance"), "tag": ("tags_parameter",)}

    def __init__(self, *, kind: str, field_name: str, boost: float, interpolation: str = "linear",
                 boosting_duration: Optional[str] = None, boosting_range_start: Optional[float] = None,
                 boosting_range_end: Optional[float] = None, boost_beyond_range: bool = False,
                 reference_point_parameter: Optional[str] = None, boosting_distance: Optional[float] = None,
                 tags_parameter: Optional[str] = None):
        _choice("scoring function kind", kind, tuple(self.NEEDS))
        if float(boost) <= 0 or float(boost) == 1.0:
            raise ValueError("boost must be a positive number other than 1.0")
        given = dict(boosting_duration=boosting_duration, boosting_range_start=boosting_range_start,
                     boosting_range_end=boosting_range_end, reference_point_parameter=reference_point_parameter,
                     boosting_distance=boosting_distance, tags_parameter=tags_parameter)
        missing = [n for n in self.NEEDS[kind] if given[n] is None]
        if missing:
            raise ValueError(f"a {kind} scoring function needs {', '.join(missing)}")
        super().__init__(kind=kind, field_name=field_name, boost=float(boost),
                         interpolation=_choice("interpolation", interpolation,
                                               ("linear", "constant", "quadratic", "logarithmic")),
                         boost_beyond_range=True if boost_beyond_range else None, **given)


class ScoringProfile(_Model):
    """text_weights ({"title": 3}) apply inside the keyword score; functions multiply the final score of
    each result by 1 + function_aggregation((boost - 1) x interpolation)."""

    def __init__(self, *, name: str, text_weights: Optional[Dict[str, float]] = None,
                 functions: Sequence[ScoringFunction] = (), function_aggregation: str = "sum"):
        super().__init__(name=name, text_weights=dict(text_weights) if text_weights else None,
                         functions=list(functions),
                         function_aggregation=_choice("function_aggregation", function_aggregation,
                                                      ("sum", "average", "minimum", "maximum", "firstMatching")))


# ----------------------------------------------------------------------------- analysis
class AnalysisComponent(_Model):
    """A tokenizer, token filter or character filter with options, used inside a CustomAnalyzer.

    tokenizers     edgeNGram, nGram (min_gram, max_gram), pattern (pattern), standard (max_token_length), ...
    token filters  edgeNGram_v2, nGram_v2, stopwords (stopwords), stemmer (language), length (min_length, max_length),
                   truncate (length), asciifolding, ...
    char filters   mapping (mappings=["-=>_"]), pattern_replace (pattern, replacement)"""

    OPTIONS = ("min_gram", "max_gram", "side", "pattern", "group", "replacement", "mappings", "max_token_length",
               "stopwords", "stopwords_list", "ignore_case", "language", "min_length", "max_length", "length",
               "preserve_original")

    def __init__(self, kind: str, **options):
        unknown = [k for k in options if k not in self.OPTIONS]
        if unknown:
            raise ValueError(f"unknown options {unknown} for the analysis component {kind!r}")
        super().__init__(kind=kind, options=options)


class CustomAnalyzer(_Model):
    """tokenizer, token_filters and char_filters are built-in names or AnalysisComponent objects."""

    def __init__(self, *, name: str, tokenizer: Union[str, AnalysisComponent] = "standard",
                 token_filters: Sequence[Union[str, AnalysisComponent]] = (),
                 char_filters: Sequence[Union[str, AnalysisComponent]] = ()):
        super().__init__(name=name, tokenizer=tokenizer, token_filters=list(token_filters),
                         char_filters=list(char_filters))


class SearchSuggester(_Model):
    """The fields that suggest() and autocomplete() read."""

    def __init__(self, *, name: str, source_fields: List[str]):
        super().__init__(name=name, source_fields=source_fields)


class SynonymMap(_Model):
    """Rules in the Solr format: "usa, united states, america" (equal) or "colour => color" (one way)."""

    def __init__(self, *, name: str, synonyms: Union[str, Sequence[str]], e_tag: Optional[str] = None):
        if isinstance(synonyms, str):
            synonyms = synonyms.splitlines()
        super().__init__(name=name, synonyms=[x for x in synonyms if x.strip()], e_tag=e_tag)


# ----------------------------------------------------------------------------- security
class EncryptionKey(_Model):
    """A customer-managed key in Azure Key Vault. Fields that are only retrievable are encrypted by the
    client (AES-256-GCM) with a data key that this key wraps."""

    def __init__(self, *, vault_url: str, key_name: str, key_version: Optional[str] = None):
        super().__init__(vault_url=vault_url.rstrip("/"), key_name=key_name, key_version=key_version)


class SensitivityLabel(_Model):
    """A sensitivity (Microsoft Purview) label and who may read documents that carry it.
    allowed_principals=["all"] means everyone; a higher priority is more restricted."""

    def __init__(self, *, label_id: str, name: Optional[str] = None, priority: int = 0,
                 allowed_principals: Sequence[str] = ()):
        super().__init__(label_id=label_id, name=name, priority=priority, allowed_principals=list(allowed_principals))


# ----------------------------------------------------------------------------- data source and skills
class SplitSkill(_Model):
    """Splits a text column into chunks; every chunk becomes one document of the index.

    source           the text column
    target           the column that receives the chunk text (default: the source column)
    mode             "pages" (up to max_length, cut at sentence ends) or "sentences"
    unit             "characters" or "tokens" (counted as 4 characters)"""
    kind = "split"

    def __init__(self, *, source: str, target: Optional[str] = None, mode: str = "pages", max_length: int = 2000,
                 overlap: int = 200, max_chunks: Optional[int] = None, unit: str = "characters"):
        if not 0 <= int(overlap) < int(max_length):
            raise ValueError("overlap must be >= 0 and smaller than max_length")
        super().__init__(source=source, target=target or source, mode=_choice("mode", mode, ("pages", "sentences")),
                         max_length=int(max_length), overlap=int(overlap), max_chunks=max_chunks,
                         unit=_choice("unit", unit, ("characters", "tokens")))


class AzureOpenAIEmbeddingSkill(_Model):
    """Embeds a text column into a vector column. Unchanged text reuses stored vectors."""
    kind = "embedding"

    def __init__(self, *, source: str, target: str, endpoint: str, deployment: str, model: Optional[str] = None,
                 dimensions: Optional[int] = None, api_version: str = "2024-10-21"):
        super().__init__(source=source, target=target, endpoint=endpoint, deployment=deployment, model=model,
                         dimensions=dimensions, api_version=api_version)


class WebApiSkill(_Model):
    """Your own HTTP endpoint: POST {"values": [{"recordId", "data": {<inputs>}}]}, which answers
    {"values": [{"recordId", "data": {<outputs>}}]}."""
    kind = "webApi"

    def __init__(self, *, url: str, inputs: Sequence[str], outputs: Sequence[str], batch_size: int = 10,
                 http_headers: Optional[Dict[str, str]] = None, resource_id: Optional[str] = None):
        if int(batch_size) < 1:
            raise ValueError("web API skill batch size must be positive")
        super().__init__(url=url, inputs=list(inputs), outputs=list(outputs), batch_size=int(batch_size),
                         http_headers=http_headers or {}, resource_id=resource_id)


class PythonSkill(_Model):
    """A Python function that adds columns to a record; made by the @skill decorator. The index stores the
    function's name only, so build_index() must be given the function: build_index("docs", skills=[classify])."""
    kind = "python"

    def __init__(self, *, name: str, outputs: Sequence[str], function: Optional[Callable] = None):
        super().__init__(name=name, outputs=list(outputs))
        self._function = function

    def __call__(self, record: dict) -> dict:
        return self._function(record)


def skill(*, outputs: Sequence[str], name: Optional[str] = None):
    """Make a pipeline step from a Python function.

        @skill(outputs=["category"])
        def classify(record):
            return {"category": "billing" if "invoice" in record["content"] else "other"}
    """
    def wrap(fn: Callable) -> PythonSkill:
        return PythonSkill(name=name or fn.__name__, outputs=outputs, function=fn)
    return wrap


class FieldMapping(_Model):
    """Fills target from source. function: base64Encode, base64Decode, urlEncode, urlDecode,
    extractTokenAtPosition (delimiter, position) or jsonArrayToStringCollection."""

    def __init__(self, *, source: str, target: str, function: Optional[str] = None, **parameters):
        super().__init__(source=source, target=target, function=function, parameters=parameters or None)


class DataSource(_Model):
    """Where build_index() reads the documents and how it prepares them.

    kind               needs
    "lakehouseTable"   workspace, lakehouse, table
    "eventhouseTable"  table; endpoint and database when it is not the index's own database; where (KQL predicate)
    "oneLakeFiles"     workspace, lakehouse, path (folder under Files)
    "adlsGen2"         endpoint (https://<account>.dfs.core.windows.net), path (<container>/<folder>)
    "azureBlob"        endpoint (https://<account>.blob.core.windows.net), path (<container>/<prefix>)
    "inline"           records: a list of dicts passed in code (never stored)

    Files give the columns content, metadata_storage_name, metadata_storage_path, metadata_storage_size and
    metadata_storage_last_modified; parsing_mode "json", "jsonArray", "jsonLines" or "delimitedText" reads
    records from each file instead. Columns with the name of an index field fill that field.

    skills             steps run in order: SplitSkill, AzureOpenAIEmbeddingSkill, WebApiSkill, @skill functions
    parent_key_field   index field that receives the source row's key when a SplitSkill makes chunks
    delete_column      rows whose delete_column equals delete_marker are left out of the index
    max_failed_items   rows that may fail before the build stops (-1: no limit). Failed rows are not indexed.
    reuse_embeddings   keep embeddings in a table and embed only new or changed text"""

    KINDS = ("lakehouseTable", "eventhouseTable", "oneLakeFiles", "adlsGen2", "azureBlob", "inline")

    def __init__(self, *, kind: str, table: Optional[str] = None, path: Optional[str] = None,
                 workspace: Optional[str] = None, lakehouse: Optional[str] = None, endpoint: Optional[str] = None,
                 database: Optional[str] = None, where: Optional[str] = None, records: Optional[list] = None,
                 parsing_mode: str = "default", delimiter: str = ",", delete_column: Optional[str] = None,
                 delete_marker: str = "true", field_mappings: Sequence[FieldMapping] = (), skills: Sequence[Any] = (),
                 parent_key_field: Optional[str] = None, max_failed_items: int = 0, reuse_embeddings: bool = True):
        _choice("data source kind", kind, self.KINDS)
        need = {"lakehouseTable": ("workspace", "lakehouse", "table"), "eventhouseTable": ("table",),
                "oneLakeFiles": ("workspace", "lakehouse"), "adlsGen2": ("endpoint", "path"),
                "azureBlob": ("endpoint", "path")}.get(kind, ())
        given = dict(table=table, path=path, workspace=workspace, lakehouse=lakehouse, endpoint=endpoint)
        missing = [n for n in need if not given[n]]
        if missing:
            raise ValueError(f"a {kind} data source needs {', '.join(missing)}")
        if endpoint and any(x in endpoint for x in ("AccountKey=", "SharedAccessSignature", "sig=", "?")):
            raise ValueError("keys and SAS tokens are not accepted; the client's Entra ID credential is used")
        if sum(isinstance(s, SplitSkill) for s in skills) > 1:
            raise ValueError("a data source can have one SplitSkill")
        super().__init__(kind=kind, database=database, where=where,
                         parsing_mode=_choice("parsing_mode", parsing_mode,
                                              ("default", "json", "jsonArray", "jsonLines", "delimitedText")),
                         delimiter=delimiter, delete_column=delete_column, delete_marker=str(delete_marker),
                         field_mappings=list(field_mappings), skills=list(skills), parent_key_field=parent_key_field,
                         max_failed_items=int(max_failed_items), reuse_embeddings=bool(reuse_embeddings), **given)
        self._records = records

    @property
    def split(self) -> Optional[SplitSkill]:
        return next((s for s in self.skills or [] if isinstance(s, SplitSkill)), None)


class SearchDefaults(_Model):
    """What search() does when the call does not say.

    mode       "hybrid", "vector" or "keyword"
    semantic   rerank the results with the default semantic configuration
    top        number of results
    k          neighbours each vector query fetches
    select     returned fields
    group_by   return only the best result per value of this field, for example the parent key of chunks"""

    def __init__(self, *, mode: Optional[str] = None, semantic: bool = False, top: int = 50, k: Optional[int] = None,
                 select: Optional[Sequence[str]] = None, group_by: Optional[str] = None):
        if mode is not None:
            _choice("mode", mode, ("hybrid", "vector", "keyword"))
        super().__init__(mode=mode, semantic=bool(semantic), top=int(top), k=k,
                         select=list(select) if select else None, group_by=group_by)


# ----------------------------------------------------------------------------- index
class SearchIndex(_Model):
    """source_table: use an EXISTING Eventhouse table whose columns carry the field names, instead of
    creating one named like the index.

    unlabeled_documents: "allow" or "deny" reads of documents with an empty sensitivity_label_field."""

    def __init__(self, *, name: str, fields: List[SearchField], vector_profiles: Sequence[VectorSearchProfile] = (),
                 semantic_configurations: Sequence[SemanticConfiguration] = (),
                 default_semantic_configuration: Optional[str] = None, scoring_profiles: Sequence[ScoringProfile] = (),
                 default_scoring_profile: Optional[str] = None, suggesters: Sequence[SearchSuggester] = (),
                 analyzers: Sequence[CustomAnalyzer] = (), data_source: Optional[DataSource] = None,
                 search_defaults: Optional[SearchDefaults] = None, encryption_key: Optional[EncryptionKey] = None,
                 sensitivity_label_field: Optional[str] = None, unlabeled_documents: str = "allow",
                 source_table: Optional[str] = None, description: Optional[str] = None, e_tag: Optional[str] = None):
        super().__init__(name=name, fields=fields, vector_profiles=list(vector_profiles),
                         semantic_configurations=list(semantic_configurations),
                         default_semantic_configuration=default_semantic_configuration,
                         scoring_profiles=list(scoring_profiles), default_scoring_profile=default_scoring_profile,
                         suggesters=list(suggesters), analyzers=list(analyzers), data_source=data_source,
                         search_defaults=search_defaults, encryption_key=encryption_key,
                         sensitivity_label_field=sensitivity_label_field,
                         unlabeled_documents=_choice("unlabeled_documents", unlabeled_documents, ("allow", "deny")),
                         source_table=source_table, description=description, e_tag=e_tag)

    # helpers used by the clients
    @property
    def key_field(self) -> SearchField:
        keys = [f for f in self.fields if f.key]
        if len(keys) != 1:
            raise ValueError("an index needs exactly one key field")
        return keys[0]

    @property
    def table(self) -> str:
        return self.source_table or self.name

    def field(self, name: str) -> SearchField:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)

    def vector_fields(self) -> List[SearchField]:
        return [f for f in self.fields if f.is_vector]

    def searchable_fields(self) -> List[str]:
        """Searchable string leaves, complex sub-fields as paths (address/city)."""
        from .._query.analysis import leaf_text_fields
        return [p for p, _, _ in leaf_text_fields(self)]

    def scoring_profile(self, name: Optional[str]) -> Optional[ScoringProfile]:
        name = name or self.default_scoring_profile
        if not name:
            return None
        sp = next((p for p in (self.scoring_profiles or []) if p.name == name), None)
        if sp is None:
            raise ValueError(f"scoring profile {name!r} is not defined on index {self.name}")
        return sp

    def suggester(self, name: str) -> SearchSuggester:
        sg = next((x for x in (self.suggesters or []) if x.name == name), None)
        if sg is None:
            raise ValueError(f"suggester {name!r} is not defined on index {self.name}")
        return sg

    def permission_fields(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}

        def visit(fields, nested=False):
            for f in fields:
                if not isinstance(f, SearchField):
                    raise ValueError("invalid index field definition")
                kind = f.permission_filter
                if kind is not None:
                    if kind not in ("userIds", "groupIds", "rbacScope"):
                        raise ValueError("unsupported permission filter kind")
                    if nested or f.fields or f.type != "Collection(Edm.String)" or f.filterable is not True:
                        raise ValueError("permission fields must be top-level, filterable Collection(Edm.String) fields")
                    if (not isinstance(f.name, str) or not f.name or "/" in f.name
                            or f.name.startswith(("fvs_", "@search."))):
                        raise ValueError("invalid permission field name")
                    out.setdefault(kind, []).append(f.name)
                if f.fields:
                    visit(f.fields, nested=True)

        visit(self.fields)
        declared = [name for names in out.values() for name in names]
        if any(sum(f.name == name for f in self.fields) != 1 for name in declared):
            raise ValueError("permission field names must be unique")
        return out

    def vector_profile(self, field: SearchField) -> VectorSearchProfile:
        profiles, name = self.vector_profiles or [], field.vector_search_profile_name
        if name is None:
            return profiles[0] if profiles else VectorSearchProfile()
        prof = next((p for p in profiles if p.name == name), None)
        if prof is None:
            raise ValueError(f"vector field {field.name} names an unknown vector profile {name!r}")
        return prof

    def semantic_configuration(self, name: Optional[str] = None) -> Optional[SemanticConfiguration]:
        configs = self.semantic_configurations or []
        if not configs:
            return None
        name = name or self.default_semantic_configuration or configs[0].name
        return next((c for c in configs if c.name == name), None)

    def to_json(self) -> Dict[str, Any]:
        return self.as_dict()

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "SearchIndex":
        from .._legacy import upgrade_index
        idx = _Model.from_dict(upgrade_index(d))
        if not isinstance(idx, cls):
            raise ValueError("invalid index definition")
        idx.permission_fields()
        return idx


__all__ = ["SearchIndex", "SearchField", "SimpleField", "SearchableField", "VectorField", "ComplexField",
           "SearchFieldDataType", "VectorSearchProfile", "VectorCompression", "AzureOpenAIVectorizer",
           "AIVisionVectorizer", "AzureMLVectorizer", "WebApiVectorizer", "SemanticConfiguration", "RerankerOptions",
           "ScoringProfile", "ScoringFunction", "CustomAnalyzer", "AnalysisComponent", "SearchSuggester", "SynonymMap",
           "EncryptionKey", "SensitivityLabel", "DataSource", "FieldMapping", "SplitSkill",
           "AzureOpenAIEmbeddingSkill", "WebApiSkill", "PythonSkill", "skill", "SearchDefaults"]
