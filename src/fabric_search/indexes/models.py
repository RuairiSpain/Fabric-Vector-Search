"""Index definition models with the names of azure.search.documents.indexes.models.

The same SearchIndex you build for Azure AI Search can be passed to
SearchIndexClient.create_or_update_index(); the SDK maps it to an Eventhouse table
(+ Vector16 encoding on vector fields + a JSON ingestion mapping) and stores the
definition in a registry table. Algorithms map as follows:

    HnswAlgorithmConfiguration          -> e-means IVF; ef_search picks the search effort
                                           (<=100 fast, <=400 balanced, else accurate)
    ExhaustiveKnnAlgorithmConfiguration -> exact (brute-force) scan, no IVF
    IvfEmeansAlgorithmConfiguration     -> Fabric-native: build/search effort, nlist, nprobe

Fabric-only keywords are prefixed fabric_.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

from ..models import _CaseInsensitiveEnum


class SearchFieldDataType:
    String = "Edm.String"
    Int32 = "Edm.Int32"
    Int64 = "Edm.Int64"
    Double = "Edm.Double"
    Single = "Edm.Single"
    Half = "Edm.Half"
    Int16 = "Edm.Int16"
    SByte = "Edm.SByte"
    Byte = "Edm.Byte"
    Boolean = "Edm.Boolean"
    DateTimeOffset = "Edm.DateTimeOffset"
    GeographyPoint = "Edm.GeographyPoint"
    ComplexType = "Edm.ComplexType"

    @staticmethod
    def Collection(typ: str) -> str:  # noqa: N802 - same name as the Azure SDK
        return f"Collection({typ})"


KQL_TYPES = {
    "Edm.String": "string", "Edm.Int32": "int", "Edm.Int64": "long", "Edm.Int16": "int", "Edm.SByte": "int",
    "Edm.Byte": "int", "Edm.Double": "real", "Edm.Single": "real", "Edm.Half": "real", "Edm.Boolean": "bool",
    "Edm.DateTimeOffset": "datetime", "Edm.GeographyPoint": "dynamic",
}


def kql_type(edm: str) -> str:
    if edm.startswith("Collection("):
        return "dynamic"
    if edm == "Edm.ComplexType":
        return "dynamic"
    return KQL_TYPES[edm]


class VectorSearchAlgorithmMetric(_CaseInsensitiveEnum):
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOT_PRODUCT = "dotProduct"
    HAMMING = "hamming"


class VectorSearchAlgorithmKind(_CaseInsensitiveEnum):
    HNSW = "hnsw"
    EXHAUSTIVE_KNN = "exhaustiveKnn"
    IVF_EMEANS = "fabricIvfEmeans"


_REGISTRY: Dict[str, type] = {}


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
            if isinstance(v, Enum):
                return v.value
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
        if not isinstance(d, dict) or "_type" not in d:
            return d
        cls = _REGISTRY[d["_type"]]
        obj = cls.__new__(cls)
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
    def __init__(self, *, name: str, type: str, key: bool = False, hidden: Optional[bool] = None,  # noqa: A002
                 retrievable: Optional[bool] = None, searchable: bool = False, filterable: bool = False,
                 sortable: bool = False, facetable: bool = False, analyzer_name: Optional[str] = None,
                 search_analyzer_name: Optional[str] = None, index_analyzer_name: Optional[str] = None,
                 synonym_map_names: Optional[List[str]] = None, fields: Optional[List["SearchField"]] = None,
                 vector_search_dimensions: Optional[int] = None, vector_search_profile_name: Optional[str] = None,
                 vector_encoding_format: Optional[str] = None, stored: Optional[bool] = None,
                 permission_filter: Optional[str] = None, normalizer_name: Optional[str] = None):
        if retrievable is None:
            retrievable = not hidden if hidden is not None else True
        super().__init__(name=name, type=type, key=key, retrievable=retrievable, searchable=searchable,
                         filterable=filterable, sortable=sortable, facetable=facetable, analyzer_name=analyzer_name,
                         search_analyzer_name=search_analyzer_name, index_analyzer_name=index_analyzer_name,
                         synonym_map_names=synonym_map_names, fields=fields,
                         vector_search_dimensions=vector_search_dimensions,
                         vector_search_profile_name=vector_search_profile_name,
                         vector_encoding_format=vector_encoding_format, stored=stored,
                         permission_filter=getattr(permission_filter, "value", permission_filter),
                         normalizer_name=normalizer_name)

    @property
    def is_vector(self) -> bool:
        return bool(self.vector_search_dimensions)


def SimpleField(*, name: str, type: str, key: bool = False, hidden: bool = False, filterable: bool = False,  # noqa: N802,A002
                sortable: bool = False, facetable: bool = False, **kw) -> SearchField:
    return SearchField(name=name, type=type, key=key, hidden=hidden, filterable=filterable, sortable=sortable,
                       facetable=facetable, searchable=False, **kw)


def SearchableField(*, name: str, collection: bool = False, key: bool = False, hidden: bool = False,  # noqa: N802
                    searchable: bool = True, filterable: bool = False, sortable: bool = False,
                    facetable: bool = False, analyzer_name: Optional[str] = None, **kw) -> SearchField:
    typ = SearchFieldDataType.Collection(SearchFieldDataType.String) if collection else SearchFieldDataType.String
    return SearchField(name=name, type=typ, key=key, hidden=hidden, searchable=searchable, filterable=filterable,
                       sortable=sortable, facetable=facetable, analyzer_name=analyzer_name, **kw)


def ComplexField(*, name: str, fields: List[SearchField], collection: bool = False, **kw) -> SearchField:  # noqa: N802
    """Stored as a dynamic column. Sub-fields keep their own attributes: filter with paths
    (address/city eq 'Madrid') and lambdas (rooms/any(r: r/rate lt 100)); searchable
    sub-fields are indexed into hidden analyzed columns."""
    typ = SearchFieldDataType.Collection("Edm.ComplexType") if collection else "Edm.ComplexType"
    return SearchField(name=name, type=typ, fields=fields, **kw)


# ----------------------------------------------------------------------------- vector search
class HnswParameters(_Model):
    def __init__(self, *, m: int = 4, ef_construction: int = 400, ef_search: int = 500,
                 metric: VectorSearchAlgorithmMetric = VectorSearchAlgorithmMetric.COSINE):
        super().__init__(m=m, ef_construction=ef_construction, ef_search=ef_search, metric=metric)


class HnswAlgorithmConfiguration(_Model):
    def __init__(self, *, name: str, parameters: Optional[HnswParameters] = None):
        super().__init__(name=name, kind=VectorSearchAlgorithmKind.HNSW, parameters=parameters or HnswParameters())


class ExhaustiveKnnParameters(_Model):
    def __init__(self, *, metric: VectorSearchAlgorithmMetric = VectorSearchAlgorithmMetric.COSINE):
        super().__init__(metric=metric)


class ExhaustiveKnnAlgorithmConfiguration(_Model):
    def __init__(self, *, name: str, parameters: Optional[ExhaustiveKnnParameters] = None):
        super().__init__(name=name, kind=VectorSearchAlgorithmKind.EXHAUSTIVE_KNN,
                         parameters=parameters or ExhaustiveKnnParameters())


class IvfEmeansParameters(_Model):
    """Fabric-native settings, same meaning as fabric_search._indexing.IndexConfig."""

    def __init__(self, *, metric: VectorSearchAlgorithmMetric = VectorSearchAlgorithmMetric.COSINE,
                 build_effort: str = "balanced", search_effort: str = "balanced", nlist: Optional[int] = None,
                 nprobe: Optional[int] = None):
        for e in (build_effort, search_effort):
            if e not in ("fast", "balanced", "accurate"):
                raise ValueError("effort must be fast | balanced | accurate")
        super().__init__(metric=metric, build_effort=build_effort, search_effort=search_effort, nlist=nlist,
                         nprobe=nprobe)


class IvfEmeansAlgorithmConfiguration(_Model):
    def __init__(self, *, name: str, parameters: Optional[IvfEmeansParameters] = None):
        super().__init__(name=name, kind=VectorSearchAlgorithmKind.IVF_EMEANS,
                         parameters=parameters or IvfEmeansParameters())


def hnsw_to_effort(ef_search: int) -> str:
    return "fast" if ef_search <= 100 else "balanced" if ef_search <= 400 else "accurate"


class VectorSearchProfile(_Model):
    def __init__(self, *, name: str, algorithm_configuration_name: str, vectorizer_name: Optional[str] = None,
                 compression_name: Optional[str] = None):
        super().__init__(name=name, algorithm_configuration_name=algorithm_configuration_name,
                         vectorizer_name=vectorizer_name, compression_name=compression_name)


class AzureOpenAIVectorizerParameters(_Model):
    def __init__(self, *, resource_url: str, deployment_name: str, model_name: Optional[str] = None,
                 api_key: Optional[str] = None, auth_identity: Any = None, dimensions: Optional[int] = None,
                 api_version: str = "2024-10-21"):
        if api_key:
            raise ValueError("keys are not stored in index definitions; the SDK calls Azure OpenAI with the "
                             "client's Entra ID credential (managed identity / service principal)")
        super().__init__(resource_url=resource_url, deployment_name=deployment_name, model_name=model_name,
                         dimensions=dimensions, api_version=api_version)


class AzureOpenAIVectorizer(_Model):
    def __init__(self, *, vectorizer_name: str, parameters: AzureOpenAIVectorizerParameters):
        super().__init__(vectorizer_name=vectorizer_name, kind="azureOpenAI", parameters=parameters)


class WebApiVectorizerParameters(_Model):
    """Custom embedding endpoint using the AI Search custom web API contract:
    POST {"values":[{"recordId":"0","data":{"text":"..."}}]} -> {"values":[{"recordId":"0","data":{"vector":[...]}}]}"""

    def __init__(self, *, url: str, http_headers: Optional[Dict[str, str]] = None, auth_resource_id: Optional[str] = None,
                 timeout_seconds: float = 30.0):
        super().__init__(url=url, http_headers=http_headers, auth_resource_id=auth_resource_id,
                         timeout_seconds=timeout_seconds)


class WebApiVectorizer(_Model):
    def __init__(self, *, vectorizer_name: str, web_api_parameters: WebApiVectorizerParameters):
        super().__init__(vectorizer_name=vectorizer_name, kind="customWebApi", web_api_parameters=web_api_parameters)


class VectorSearchCompressionRescoreStorageMethod(_CaseInsensitiveEnum):
    PRESERVE_ORIGINALS = "preserveOriginals"
    DISCARD_ORIGINALS = "discardOriginals"


class RescoringOptions(_Model):
    def __init__(self, *, enable_rescoring: Optional[bool] = True, default_oversampling: Optional[float] = None,
                 rescore_storage_method: Optional[str] = None):
        super().__init__(enable_rescoring=enable_rescoring, default_oversampling=default_oversampling,
                         rescore_storage_method=getattr(rescore_storage_method, "value", rescore_storage_method))


class ScalarQuantizationParameters(_Model):
    def __init__(self, *, quantized_data_type: Optional[str] = "int8"):
        super().__init__(quantized_data_type=getattr(quantized_data_type, "value", quantized_data_type))


class ScalarQuantizationCompression(_Model):
    """int8 codes (absmax per vector) in a hidden column; candidates are scored on the codes, then
    rescored with the original vectors (rescoring_options). truncation_dimension keeps the first
    N dimensions (Matryoshka embeddings such as text-embedding-3)."""

    def __init__(self, *, compression_name: str, parameters: Optional[ScalarQuantizationParameters] = None,
                 rescoring_options: Optional[RescoringOptions] = None, truncation_dimension: Optional[int] = None,
                 rerank_with_original_vectors: Optional[bool] = None, default_oversampling: Optional[float] = None):
        if rescoring_options is None and (rerank_with_original_vectors is not None or default_oversampling):
            rescoring_options = RescoringOptions(enable_rescoring=rerank_with_original_vectors is not False,
                                                 default_oversampling=default_oversampling)
        super().__init__(compression_name=compression_name, kind="scalarQuantization",
                         parameters=parameters or ScalarQuantizationParameters(), rescoring_options=rescoring_options,
                         truncation_dimension=truncation_dimension)


class BinaryQuantizationCompression(_Model):
    """1 bit per dimension packed into 64-bit longs; Hamming-distance candidates, then rescoring."""

    def __init__(self, *, compression_name: str, rescoring_options: Optional[RescoringOptions] = None,
                 truncation_dimension: Optional[int] = None, rerank_with_original_vectors: Optional[bool] = None,
                 default_oversampling: Optional[float] = None):
        if rescoring_options is None and (rerank_with_original_vectors is not None or default_oversampling):
            rescoring_options = RescoringOptions(enable_rescoring=rerank_with_original_vectors is not False,
                                                 default_oversampling=default_oversampling)
        super().__init__(compression_name=compression_name, kind="binaryQuantization",
                         rescoring_options=rescoring_options, truncation_dimension=truncation_dimension)


class AIServicesVisionParameters(_Model):
    """Azure AI Vision multimodal embeddings (vectorizeImage / vectorizeText). Entra ID auth."""

    def __init__(self, *, resource_uri: str, model_version: str = "2023-04-15", api_version: str = "2024-02-01"):
        super().__init__(resource_uri=resource_uri, model_version=model_version, api_version=api_version)


class AIServicesVisionVectorizer(_Model):
    def __init__(self, *, vectorizer_name: str, ai_services_vision_parameters: AIServicesVisionParameters):
        super().__init__(vectorizer_name=vectorizer_name, kind="aiServicesVision",
                         ai_services_vision_parameters=ai_services_vision_parameters)


class AzureMachineLearningParameters(_Model):
    """A Foundry / Azure ML online endpoint (e.g. Cohere-embed-v3-multilingual). Entra ID auth
    with resource_id (scope https://ml.azure.com by default)."""

    def __init__(self, *, scoring_uri: str, model_name: Optional[str] = None, resource_id: Optional[str] = None,
                 timeout: Optional[str] = None, region: Optional[str] = None):
        super().__init__(scoring_uri=scoring_uri, model_name=model_name, resource_id=resource_id, timeout=timeout,
                         region=region)


class AzureMachineLearningVectorizer(_Model):
    def __init__(self, *, vectorizer_name: str, aml_parameters: AzureMachineLearningParameters):
        super().__init__(vectorizer_name=vectorizer_name, kind="aml", aml_parameters=aml_parameters)


class VectorSearch(_Model):
    def __init__(self, *, profiles: Optional[List[VectorSearchProfile]] = None, algorithms: Optional[List[Any]] = None,
                 vectorizers: Optional[List[Any]] = None, compressions: Optional[List[Any]] = None):
        super().__init__(profiles=profiles or [], algorithms=algorithms or [], vectorizers=vectorizers or [],
                         compressions=compressions or [])


# ----------------------------------------------------------------------------- semantic (reranker)
class SemanticField(_Model):
    def __init__(self, *, field_name: str):
        super().__init__(field_name=field_name)


class SemanticPrioritizedFields(_Model):
    def __init__(self, *, title_field: Optional[SemanticField] = None,
                 content_fields: Optional[List[SemanticField]] = None,
                 keywords_fields: Optional[List[SemanticField]] = None):
        super().__init__(title_field=title_field, content_fields=content_fields or [],
                         keywords_fields=keywords_fields or [])


class FabricRerankerParameters(_Model):
    """Which model reranks for query_type='semantic' (Fabric has no built-in semantic ranker).

    kind:
      'azureOpenAIChat'   LLM judge, 0-4 relevance (resource_url, deployment_name). Slowest.
      'webApi'            POST {query, documents} -> {scores} (url).
      'feature'           in-process learned feature model, a few ms (feature_weights).
      'onnxCrossEncoder'  in-process ONNX cross-encoder on CPU, tens of ms (model_path, tokenizer_path).
      'cascade'           stages: a list of FabricRerankerParameters, each with a smaller window.
    Shared options: window (passages this stage reads), cache_size / cache_ttl_seconds (score
    cache), parallel_requests (split the remote kinds into concurrent calls), passage_words
    (query-aware trimming before the model reads a passage)."""

    KINDS = ("azureOpenAIChat", "webApi", "feature", "onnxCrossEncoder", "cascade")

    def __init__(self, *, kind: str = "azureOpenAIChat", resource_url: Optional[str] = None,
                 deployment_name: Optional[str] = None, url: Optional[str] = None, window: int = 50,
                 api_version: str = "2024-10-21", model_path: Optional[str] = None,
                 tokenizer_path: Optional[str] = None, max_length: Optional[int] = None,
                 passage_words: Optional[int] = None, batch_size: Optional[int] = None,
                 threads: Optional[int] = None, temperature: Optional[float] = None,
                 feature_weights: Optional[dict] = None, stages: Optional[list] = None,
                 early_exit_margin: Optional[float] = None, early_exit_min: Optional[float] = None,
                 cache_size: Optional[int] = None, cache_ttl_seconds: Optional[float] = None,
                 parallel_requests: Optional[int] = None):
        if kind not in self.KINDS:
            raise ValueError("kind must be " + " | ".join(self.KINDS))
        if window is None or int(window) <= 0:
            raise ValueError("window must be a positive number of passages")
        if kind == "azureOpenAIChat" and (resource_url is None) != (deployment_name is None):
            raise ValueError("azureOpenAIChat needs both resource_url and deployment_name")
        if kind == "webApi" and stages:
            raise ValueError("stages are only valid for kind='cascade'")
        if kind == "onnxCrossEncoder" and not (model_path and tokenizer_path):
            raise ValueError("onnxCrossEncoder needs model_path and tokenizer_path (Lakehouse Files paths work)")
        if kind == "cascade":
            if not stages:
                raise ValueError("cascade needs stages=[FabricRerankerParameters(...), ...]")
            ws = [s.window for s in stages]
            if ws[0] > window or ws != sorted(ws, reverse=True):
                raise ValueError("cascade stage windows must not grow and must fit inside window")
            if any(s.kind == "cascade" for s in stages):
                raise ValueError("cascades cannot be nested")
        if parallel_requests is not None and parallel_requests < 1:
            raise ValueError("parallel_requests must be >= 1")
        super().__init__(kind=kind, resource_url=resource_url, deployment_name=deployment_name, url=url,
                         window=window, api_version=api_version, model_path=model_path,
                         tokenizer_path=tokenizer_path, max_length=max_length, passage_words=passage_words,
                         batch_size=batch_size, threads=threads, temperature=temperature,
                         feature_weights=feature_weights, stages=stages, early_exit_margin=early_exit_margin,
                         early_exit_min=early_exit_min, cache_size=cache_size,
                         cache_ttl_seconds=cache_ttl_seconds, parallel_requests=parallel_requests)


class SemanticConfiguration(_Model):
    def __init__(self, *, name: str, prioritized_fields: SemanticPrioritizedFields,
                 fabric_reranker: Optional[FabricRerankerParameters] = None, ranking_order: Optional[str] = None):
        super().__init__(name=name, prioritized_fields=prioritized_fields, fabric_reranker=fabric_reranker,
                         ranking_order=ranking_order)


class SemanticSearch(_Model):
    def __init__(self, *, configurations: Optional[List[SemanticConfiguration]] = None,
                 default_configuration_name: Optional[str] = None):
        super().__init__(configurations=configurations or [], default_configuration_name=default_configuration_name)


# ----------------------------------------------------------------------------- scoring profiles
class ScoringFunctionInterpolation(_CaseInsensitiveEnum):
    LINEAR = "linear"
    CONSTANT = "constant"
    QUADRATIC = "quadratic"
    LOGARITHMIC = "logarithmic"


class ScoringFunctionAggregation(_CaseInsensitiveEnum):
    SUM = "sum"
    AVERAGE = "average"
    MINIMUM = "minimum"
    MAXIMUM = "maximum"
    FIRST_MATCHING = "firstMatching"


class TextWeights(_Model):
    def __init__(self, *, weights: Dict[str, float]):
        super().__init__(weights=dict(weights))


class FreshnessScoringParameters(_Model):
    def __init__(self, *, boosting_duration: str):
        super().__init__(boosting_duration=boosting_duration)


class MagnitudeScoringParameters(_Model):
    def __init__(self, *, boosting_range_start: float, boosting_range_end: float,
                 should_boost_beyond_range_by_constant: Optional[bool] = None):
        super().__init__(boosting_range_start=boosting_range_start, boosting_range_end=boosting_range_end,
                         should_boost_beyond_range_by_constant=should_boost_beyond_range_by_constant)


class DistanceScoringParameters(_Model):
    def __init__(self, *, reference_point_parameter: str, boosting_distance: float):
        super().__init__(reference_point_parameter=reference_point_parameter, boosting_distance=boosting_distance)


class TagScoringParameters(_Model):
    def __init__(self, *, tags_parameter: str):
        super().__init__(tags_parameter=tags_parameter)


class _ScoringFunction(_Model):
    def __init__(self, *, type: str, field_name: str, boost: float, parameters, interpolation=None):  # noqa: A002
        if float(boost) <= 0 or float(boost) == 1.0:
            raise ValueError("boost must be a positive number other than 1.0")
        super().__init__(type=type, field_name=field_name, boost=float(boost), parameters=parameters,
                         interpolation=getattr(interpolation, "value", interpolation) or "linear")


class FreshnessScoringFunction(_ScoringFunction):
    def __init__(self, *, field_name: str, boost: float, parameters: FreshnessScoringParameters, interpolation=None):
        super().__init__(type="freshness", field_name=field_name, boost=boost, parameters=parameters,
                         interpolation=interpolation)


class MagnitudeScoringFunction(_ScoringFunction):
    def __init__(self, *, field_name: str, boost: float, parameters: MagnitudeScoringParameters, interpolation=None):
        super().__init__(type="magnitude", field_name=field_name, boost=boost, parameters=parameters,
                         interpolation=interpolation)


class DistanceScoringFunction(_ScoringFunction):
    def __init__(self, *, field_name: str, boost: float, parameters: DistanceScoringParameters, interpolation=None):
        super().__init__(type="distance", field_name=field_name, boost=boost, parameters=parameters,
                         interpolation=interpolation)


class TagScoringFunction(_ScoringFunction):
    def __init__(self, *, field_name: str, boost: float, parameters: TagScoringParameters, interpolation=None):
        super().__init__(type="tag", field_name=field_name, boost=boost, parameters=parameters,
                         interpolation=interpolation)


class ScoringProfile(_Model):
    """Text weights are applied inside the BM25 query (per-field scores); functions multiply the
    fused score of each result in the ranked window by 1 + aggregate((boost - 1) x interpolation)."""

    def __init__(self, *, name: str, text_weights: Optional[TextWeights] = None, functions: Optional[list] = None,
                 function_aggregation: Optional[str] = None):
        super().__init__(name=name, text_weights=text_weights, functions=functions or [],
                         function_aggregation=getattr(function_aggregation, "value", function_aggregation) or "sum")


# ----------------------------------------------------------------------------- analysis
class LexicalAnalyzerName:
    STANDARD_LUCENE = "standard.lucene"
    STANDARD_ASCII_FOLDING_LUCENE = "standardasciifolding.lucene"
    KEYWORD = "keyword"
    PATTERN = "pattern"
    SIMPLE = "simple"
    STOP = "stop"
    WHITESPACE = "whitespace"
    EN_LUCENE = "en.lucene"
    EN_MICROSOFT = "en.microsoft"
    ES_LUCENE = "es.lucene"
    ES_MICROSOFT = "es.microsoft"
    FR_LUCENE = "fr.lucene"
    DE_LUCENE = "de.lucene"
    PT_LUCENE = "pt-pt.lucene"
    IT_LUCENE = "it.lucene"
    NL_LUCENE = "nl.lucene"


class _AnalysisComponent(_Model):
    odata_kind = ""

    def __init__(self, *, name: str, **kw):
        super().__init__(name=name, odata_kind=self.odata_kind, **kw)


class CustomAnalyzer(_Model):
    def __init__(self, *, name: str, tokenizer_name: str, token_filters: Optional[List[str]] = None,
                 char_filters: Optional[List[str]] = None):
        super().__init__(name=name, tokenizer_name=getattr(tokenizer_name, "value", tokenizer_name),
                         token_filters=[getattr(x, "value", x) for x in (token_filters or [])],
                         char_filters=[getattr(x, "value", x) for x in (char_filters or [])])


class PatternAnalyzer(_Model):
    def __init__(self, *, name: str, pattern: str = r"\W+", lower_case_terms: bool = True,
                 stopwords: Optional[List[str]] = None, flags: Optional[str] = None):
        super().__init__(name=name, pattern=pattern, lower_case_terms=lower_case_terms, stopwords=stopwords, flags=flags)


class StopAnalyzer(_Model):
    def __init__(self, *, name: str, stopwords: Optional[List[str]] = None):
        super().__init__(name=name, stopwords=stopwords)


class LuceneStandardAnalyzer(_Model):
    def __init__(self, *, name: str, max_token_length: int = 255, stopwords: Optional[List[str]] = None):
        super().__init__(name=name, max_token_length=max_token_length, stopwords=stopwords)


class EdgeNGramTokenizer(_AnalysisComponent):
    odata_kind = "edgeNGram"


class NGramTokenizer(_AnalysisComponent):
    odata_kind = "nGram"


class PatternTokenizer(_AnalysisComponent):
    odata_kind = "pattern"


class LuceneStandardTokenizer(_AnalysisComponent):
    odata_kind = "standard_v2"


class EdgeNGramTokenFilter(_AnalysisComponent):
    odata_kind = "edgeNGram_v2"


class NGramTokenFilter(_AnalysisComponent):
    odata_kind = "nGram_v2"


class StopwordsTokenFilter(_AnalysisComponent):
    odata_kind = "stopwords"


class StemmerTokenFilter(_AnalysisComponent):
    odata_kind = "stemmer"


class LengthTokenFilter(_AnalysisComponent):
    odata_kind = "length"


class TruncateTokenFilter(_AnalysisComponent):
    odata_kind = "truncate"


class AsciiFoldingTokenFilter(_AnalysisComponent):
    odata_kind = "asciifolding"


class MappingCharFilter(_AnalysisComponent):
    odata_kind = "mapping"


class PatternReplaceCharFilter(_AnalysisComponent):
    odata_kind = "pattern_replace"


# ----------------------------------------------------------------------------- security
class PermissionFilter:
    USER_IDS = "userIds"
    GROUP_IDS = "groupIds"
    RBAC_SCOPE = "rbacScope"


class SearchResourceEncryptionKey(_Model):
    """Customer-managed key in Azure Key Vault. The SDK encrypts retrievable-only fields client-side
    (AES-256-GCM, data key wrapped with this key by Key Vault); see docs/15."""

    def __init__(self, *, key_name: str, key_version: Optional[str] = None, vault_uri: str,
                 application_id: Optional[str] = None, application_secret: Optional[str] = None, identity: Any = None):
        if application_secret:
            raise ValueError("use Entra ID (managed identity / service principal credential), not application_secret")
        super().__init__(key_name=key_name, key_version=key_version, vault_uri=vault_uri.rstrip("/"),
                         application_id=application_id, identity=identity)


class FabricSensitivityLabel(_Model):
    """A sensitivity (Microsoft Purview) label and who may read documents that carry it.
    allowed_principals=['all'] means everyone; higher priority = more restricted."""

    def __init__(self, *, label_id: str, name: Optional[str] = None, priority: int = 0,
                 allowed_principals: Optional[List[str]] = None):
        super().__init__(label_id=label_id, name=name, priority=priority, allowed_principals=allowed_principals or [])


class SearchSuggester(_Model):
    def __init__(self, *, name: str, source_fields: List[str]):
        super().__init__(name=name, source_fields=source_fields)


class CorsOptions(_Model):
    def __init__(self, *, allowed_origins: List[str], max_age_in_seconds: Optional[int] = None):
        super().__init__(allowed_origins=allowed_origins, max_age_in_seconds=max_age_in_seconds)


class SynonymMap(_Model):
    """Solr format: 'usa, united states, america' (equivalent) or 'colour => color' (explicit)."""

    def __init__(self, *, name: str, synonyms: Sequence[str], format: str = "solr",  # noqa: A002
                 encryption_key: Any = None, e_tag: Optional[str] = None):
        if isinstance(synonyms, str):
            synonyms = synonyms.splitlines()
        if format != "solr":
            raise ValueError("synonym maps use format='solr'")
        super().__init__(name=name, synonyms=[x for x in synonyms if x.strip()], format=format, e_tag=e_tag)


# ----------------------------------------------------------------------------- index
class SearchIndex(_Model):
    """fabric_source_table: map onto an EXISTING Eventhouse table instead of creating one
    (drop-in); its columns must carry the field names. Default: a table named like the index."""

    def __init__(self, *, name: str, fields: List[SearchField], vector_search: Optional[VectorSearch] = None,
                 semantic_search: Optional[SemanticSearch] = None, scoring_profiles: Optional[List[ScoringProfile]] = None,
                 default_scoring_profile: Optional[str] = None, suggesters: Optional[List[SearchSuggester]] = None,
                 cors_options: Optional[CorsOptions] = None, analyzers: Optional[list] = None,
                 encryption_key: Any = None, similarity: Any = None, e_tag: Optional[str] = None,
                 description: Optional[str] = None, fabric_source_table: Optional[str] = None,
                 tokenizers: Optional[list] = None, token_filters: Optional[list] = None,
                 char_filters: Optional[list] = None, normalizers: Optional[list] = None,
                 permission_filter_option: Optional[str] = None,
                 fabric_sensitivity_label_field: Optional[str] = None,
                 fabric_sensitivity_label_unlabeled: Optional[str] = None):
        if fabric_sensitivity_label_unlabeled not in (None, "allow", "deny"):
            raise ValueError("fabric_sensitivity_label_unlabeled must be 'allow' or 'deny'")
        super().__init__(name=name, fields=fields, vector_search=vector_search, semantic_search=semantic_search,
                         scoring_profiles=scoring_profiles, default_scoring_profile=default_scoring_profile,
                         suggesters=suggesters, cors_options=cors_options, analyzers=analyzers,
                         encryption_key=encryption_key, similarity=similarity, e_tag=e_tag, description=description,
                         fabric_source_table=fabric_source_table, tokenizers=tokenizers, token_filters=token_filters,
                         char_filters=char_filters, normalizers=normalizers,
                         permission_filter_option=getattr(permission_filter_option, "value", permission_filter_option),
                         fabric_sensitivity_label_field=fabric_sensitivity_label_field,
                         fabric_sensitivity_label_unlabeled=fabric_sensitivity_label_unlabeled)

    # helpers used by the clients
    @property
    def key_field(self) -> SearchField:
        keys = [f for f in self.fields if f.key]
        if len(keys) != 1:
            raise ValueError("an index needs exactly one key field")
        return keys[0]

    @property
    def table(self) -> str:
        return self.fabric_source_table or self.name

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

    def scoring_profile(self, name: Optional[str]):
        name = name or self.default_scoring_profile
        if not name:
            return None
        sp = next((p for p in (self.scoring_profiles or []) if p.name == name), None)
        if sp is None:
            raise ValueError(f"scoring profile {name!r} is not defined on index {self.name}")
        return sp

    def suggester(self, name: str):
        sg = next((x for x in (self.suggesters or []) if x.name == name), None)
        if sg is None:
            raise ValueError(f"suggester {name!r} is not defined on index {self.name}")
        return sg

    def permission_fields(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        option = self.permission_filter_option
        if option not in (None, "enabled", "disabled"):
            raise ValueError("permission_filter_option must be 'enabled' or 'disabled'")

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
        if (out and option == "disabled") or (option == "enabled" and not out):
            raise ValueError("permission_filter_option conflicts with the declared permission fields")
        return out

    def profile_for(self, vector_field: SearchField):
        vs = self.vector_search or VectorSearch()
        prof = next((p for p in vs.profiles if p.name == vector_field.vector_search_profile_name), None)
        if prof is None:
            raise ValueError(f"vector field {vector_field.name} has no vector_search_profile_name in vector_search")
        algo = next((a for a in vs.algorithms if a.name == prof.algorithm_configuration_name), None)
        vec = next((v for v in vs.vectorizers if v.vectorizer_name == prof.vectorizer_name), None) \
            if prof.vectorizer_name else None
        comp = next((c for c in vs.compressions if c.compression_name == prof.compression_name), None) \
            if prof.compression_name else None
        return prof, algo, vec, comp

    def semantic_configuration(self, name: Optional[str]) -> Optional[SemanticConfiguration]:
        ss = self.semantic_search
        if ss is None or not ss.configurations:
            return None
        name = name or ss.default_configuration_name or ss.configurations[0].name
        return next((c for c in ss.configurations if c.name == name), None)

    def to_json(self) -> Dict[str, Any]:
        return self.as_dict()

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "SearchIndex":
        idx = _Model.from_dict(d)
        if not isinstance(idx, cls):
            raise ValueError("invalid index definition")
        idx.permission_fields()
        return idx


class SearchIndexStatistics(_Model):
    def __init__(self, *, document_count: int, storage_size: int, vector_index_size: int = 0,
                 fabric_index_version: Optional[int] = None, fabric_unindexed_rows: Optional[int] = None):
        super().__init__(document_count=document_count, storage_size=storage_size, vector_index_size=vector_index_size,
                         fabric_index_version=fabric_index_version, fabric_unindexed_rows=fabric_unindexed_rows)


class AnalyzeTextOptions(_Model):
    def __init__(self, *, text: str, analyzer_name: Optional[str] = None, **kw):
        super().__init__(text=text, analyzer_name=analyzer_name, **kw)


class AnalyzedTokenInfo(_Model):
    def __init__(self, *, token: str, start_offset: int, end_offset: int, position: int):
        super().__init__(token=token, start_offset=start_offset, end_offset=end_offset, position=position)


class AnalyzeResult(_Model):
    def __init__(self, *, tokens: List[AnalyzedTokenInfo]):
        super().__init__(tokens=tokens)


# ----------------------------------------------------------------------------- indexers, data sources, skillsets
class IndexingSchedule(_Model):
    def __init__(self, *, interval: str, start_time: Optional[str] = None):
        super().__init__(interval=interval, start_time=start_time)


class FieldMappingFunction(_Model):
    """base64Encode, base64Decode, extractTokenAtPosition, jsonArrayToStringCollection, urlEncode, urlDecode."""

    def __init__(self, *, name: str, parameters: Optional[Dict[str, Any]] = None):
        super().__init__(name=name, parameters=parameters or {})


class FieldMapping(_Model):
    def __init__(self, *, source_field_name: str, target_field_name: Optional[str] = None,
                 mapping_function: Optional[FieldMappingFunction] = None):
        super().__init__(source_field_name=source_field_name, target_field_name=target_field_name or source_field_name,
                         mapping_function=mapping_function)


class IndexingParameters(_Model):
    def __init__(self, *, batch_size: Optional[int] = None, max_failed_items: Optional[int] = 0,
                 max_failed_items_per_batch: Optional[int] = 0, configuration: Optional[Dict[str, Any]] = None):
        super().__init__(batch_size=batch_size, max_failed_items=max_failed_items,
                         max_failed_items_per_batch=max_failed_items_per_batch, configuration=configuration or {})


class SearchIndexerCache(_Model):
    """AI Search name: SearchIndexer.cache. In Fabric the cache reuses embedding-skill outputs.

    Each chunk is fingerprinted (skill, endpoint, deployment, model, dimensions, exact text). A chunk
    whose fingerprint is already cached is not sent to the embedding model again, so unchanged rows
    cost nothing after reset_indexer() or a rebuild, and a changed model never reuses old vectors.

    fabric_table               KQL table holding the cache (default "<indexer name>_embcache")
    fabric_reuse_embeddings    False turns reuse off while keeping the definition
    storage_connection_string, enable_reprocessing, id: accepted for AI Search compatibility
                               (the cache always lives in the Eventhouse database of the indexer)
    """

    def __init__(self, *, storage_connection_string: Optional[str] = None, enable_reprocessing: Optional[bool] = None,
                 id: Optional[str] = None, fabric_table: Optional[str] = None,  # noqa: A002
                 fabric_reuse_embeddings: bool = True):
        super().__init__(storage_connection_string=storage_connection_string, enable_reprocessing=enable_reprocessing,
                         id=id, fabric_table=fabric_table, fabric_reuse_embeddings=fabric_reuse_embeddings)


class SearchIndexer(_Model):
    """Two ways to run an indexer:

    * SDK pipeline (data_source_name set): run_indexer() reads the data source (OneLake files,
      a Lakehouse Delta table through OneLake, ADLS Gen2, Blob, an Eventhouse table, or inline
      records), applies field mappings, runs the skillset (chunking, embeddings, custom skills,
      index projections) and uploads with the SearchClient. High-water-mark change detection and
      soft-delete detection keep it incremental. Run it from a scheduled Fabric notebook.
    * Fabric job (fabric_workspace_id + fabric_item_id): run_indexer() starts that notebook or
      pipeline through the Fabric REST API (the root package's incremental / maintain notebooks).
    """

    def __init__(self, *, name: str, target_index_name: str, data_source_name: Optional[str] = None,
                 skillset_name: Optional[str] = None, fabric_workspace_id: Optional[str] = None,
                 fabric_item_id: Optional[str] = None, fabric_job_type: str = "RunNotebook",
                 parameters: Any = None, field_mappings: Optional[List[FieldMapping]] = None,
                 output_field_mappings: Optional[List[FieldMapping]] = None,
                 schedule: Optional[IndexingSchedule] = None, description: Optional[str] = None,
                 is_disabled: Optional[bool] = None, e_tag: Optional[str] = None,
                 cache: Optional[SearchIndexerCache] = None):
        if not data_source_name and not (fabric_workspace_id and fabric_item_id):
            raise ValueError("give data_source_name= (SDK pipeline) or fabric_workspace_id= + fabric_item_id= (Fabric job)")
        super().__init__(name=name, target_index_name=target_index_name, data_source_name=data_source_name,
                         skillset_name=skillset_name, fabric_workspace_id=fabric_workspace_id,
                         fabric_item_id=fabric_item_id, fabric_job_type=fabric_job_type,
                         parameters=parameters if parameters is not None else {},
                         field_mappings=field_mappings or [], output_field_mappings=output_field_mappings or [],
                         schedule=schedule, description=description, is_disabled=is_disabled, cache=cache)


class IndexerExecutionResult(_Model):
    def __init__(self, *, status: str, start_time: Optional[str] = None, end_time: Optional[str] = None,
                 error_message: Optional[str] = None, fabric_job_instance_id: Optional[str] = None,
                 exit_value: Optional[str] = None, item_count: int = 0, failed_item_count: int = 0,
                 errors: Optional[list] = None, warnings: Optional[list] = None,
                 final_tracking_state: Optional[str] = None, initial_tracking_state: Optional[str] = None,
                 fabric_embeddings_created: int = 0, fabric_embeddings_reused: int = 0):
        super().__init__(status=status, start_time=start_time, end_time=end_time, error_message=error_message,
                         fabric_job_instance_id=fabric_job_instance_id, exit_value=exit_value, item_count=item_count,
                         failed_item_count=failed_item_count, errors=errors or [], warnings=warnings or [],
                         final_tracking_state=final_tracking_state, initial_tracking_state=initial_tracking_state,
                         fabric_embeddings_created=fabric_embeddings_created,
                         fabric_embeddings_reused=fabric_embeddings_reused)


class SearchIndexerStatus(_Model):
    def __init__(self, *, name: str, status: str, last_result: Optional[IndexerExecutionResult] = None,
                 execution_history: Optional[list] = None):
        super().__init__(name=name, status=status, last_result=last_result, execution_history=execution_history or [])


class SearchIndexerDataContainer(_Model):
    """name: folder / container / table; query: path prefix, file glob or KQL where clause."""

    def __init__(self, *, name: str, query: Optional[str] = None):
        super().__init__(name=name, query=query)


class HighWaterMarkChangeDetectionPolicy(_Model):
    def __init__(self, *, high_water_mark_column_name: str):
        super().__init__(high_water_mark_column_name=high_water_mark_column_name)


class SoftDeleteColumnDeletionDetectionPolicy(_Model):
    def __init__(self, *, soft_delete_column_name: str, soft_delete_marker_value: str):
        super().__init__(soft_delete_column_name=soft_delete_column_name, soft_delete_marker_value=soft_delete_marker_value)


class SearchIndexerDataSourceType:
    FABRIC_ONELAKE_FILES = "onelake"          # Lakehouse Files folder (txt, md, html, json, csv, pdf*)
    FABRIC_LAKEHOUSE_TABLE = "fabricLakehouseTable"   # Delta rows via a trusted operator-supplied reader
    FABRIC_EVENTHOUSE_TABLE = "fabricEventhouseTable"
    ADLS_GEN2 = "adlsgen2"
    AZURE_BLOB = "azureblob"
    INLINE = "fabricInline"                   # records passed in code (notebooks, tests)


class SearchIndexerDataSourceConnection(_Model):
    """connection_string, by type (no keys; the indexer client's Entra credential is used):
        onelake / fabricLakehouseTable   "workspace=<id or name>;item=<lakehouse id or name>"
        adlsgen2 / azureblob             "https://<account>.dfs|blob.core.windows.net"
        fabricEventhouseTable            "https://<eventhouse>.kusto.fabric.microsoft.com;database=<db>"
        fabricInline                     unused; pass fabric_records=[...]"""

    def __init__(self, *, name: str, type: str, connection_string: Optional[str] = None,  # noqa: A002
                 container: Optional[SearchIndexerDataContainer] = None,
                 data_change_detection_policy: Any = None, data_deletion_detection_policy: Any = None,
                 description: Optional[str] = None, fabric_records: Optional[list] = None,
                 e_tag: Optional[str] = None, **kw):
        if connection_string and ("AccountKey=" in connection_string or "SharedAccessSignature" in connection_string
                                  or "sig=" in connection_string):
            raise ValueError("keys and SAS tokens are not accepted; the indexer uses its Entra ID credential")
        super().__init__(name=name, type=type, connection_string=connection_string, container=container,
                         data_change_detection_policy=data_change_detection_policy,
                         data_deletion_detection_policy=data_deletion_detection_policy, description=description,
                         fabric_records=fabric_records, **kw)


class InputFieldMappingEntry(_Model):
    def __init__(self, *, name: str, source: Optional[str] = None, source_context: Optional[str] = None,
                 inputs: Optional[list] = None):
        super().__init__(name=name, source=source, source_context=source_context, inputs=inputs)


class OutputFieldMappingEntry(_Model):
    def __init__(self, *, name: str, target_name: Optional[str] = None):
        super().__init__(name=name, target_name=target_name or name)


class _Skill(_Model):
    odata_type = ""

    def __init__(self, *, inputs: List[InputFieldMappingEntry], outputs: List[OutputFieldMappingEntry],
                 name: Optional[str] = None, description: Optional[str] = None, context: Optional[str] = None, **kw):
        super().__init__(odata_type=self.odata_type, inputs=inputs, outputs=outputs, name=name,
                         description=description, context=context or "/document", **kw)


class SplitSkill(_Skill):
    """Chunking. text_split_mode 'pages' (maximum_page_length chars, page_overlap_length overlap,
    split on sentence boundaries) or 'sentences'. unit 'characters' or 'azureOpenAITokens'
    (approximated as 4 characters per token)."""
    odata_type = "#Microsoft.Skills.Text.SplitSkill"

    def __init__(self, *, inputs, outputs, text_split_mode: str = "pages", maximum_page_length: int = 2000,
                 page_overlap_length: int = 0, maximum_pages_to_take: int = 0, unit: str = "characters", **kw):
        super().__init__(inputs=inputs, outputs=outputs, text_split_mode=getattr(text_split_mode, "value", text_split_mode),
                         maximum_page_length=maximum_page_length, page_overlap_length=page_overlap_length,
                         maximum_pages_to_take=maximum_pages_to_take, unit=unit, **kw)


class AzureOpenAIEmbeddingSkill(_Skill):
    odata_type = "#Microsoft.Skills.Text.AzureOpenAIEmbeddingSkill"

    def __init__(self, *, inputs, outputs, resource_url: str, deployment_name: str, model_name: Optional[str] = None,
                 dimensions: Optional[int] = None, api_version: str = "2024-10-21", **kw):
        if kw.get("api_key"):
            raise ValueError("api_key is not accepted; the indexer uses its Entra ID credential")
        super().__init__(inputs=inputs, outputs=outputs, resource_url=resource_url, deployment_name=deployment_name,
                         model_name=model_name, dimensions=dimensions, api_version=api_version, **kw)


class WebApiSkill(_Skill):
    """Custom skill: POST {"values": [{"recordId", "data": {...inputs}}]} -> {"values": [{"recordId", "data": {...}}]}."""
    odata_type = "#Microsoft.Skills.Custom.WebApiSkill"

    def __init__(self, *, inputs, outputs, uri: str, http_headers: Optional[Dict[str, str]] = None,
                 http_method: str = "POST", timeout: Optional[str] = None, batch_size: int = 10,
                 auth_resource_id: Optional[str] = None, **kw):
        super().__init__(inputs=inputs, outputs=outputs, uri=uri, http_headers=http_headers or {},
                         http_method=http_method, timeout=timeout, batch_size=batch_size,
                         auth_resource_id=auth_resource_id, **kw)


class ShaperSkill(_Skill):
    odata_type = "#Microsoft.Skills.Util.ShaperSkill"


class MergeSkill(_Skill):
    odata_type = "#Microsoft.Skills.Text.MergeSkill"

    def __init__(self, *, inputs, outputs, insert_pre_tag: str = " ", insert_post_tag: str = " ", **kw):
        super().__init__(inputs=inputs, outputs=outputs, insert_pre_tag=insert_pre_tag, insert_post_tag=insert_post_tag, **kw)


class ConditionalSkill(_Skill):
    """inputs: condition (e.g. '= $(/document/language) == null'), whenTrue, whenFalse; output: output."""
    odata_type = "#Microsoft.Skills.Util.ConditionalSkill"


class SearchIndexerIndexProjectionSelector(_Model):
    def __init__(self, *, target_index_name: str, parent_key_field_name: str, source_context: str,
                 mappings: List[InputFieldMappingEntry]):
        super().__init__(target_index_name=target_index_name, parent_key_field_name=parent_key_field_name,
                         source_context=source_context, mappings=mappings)


class SearchIndexerIndexProjectionsParameters(_Model):
    def __init__(self, *, projection_mode: str = "skipIndexingParentDocuments"):
        super().__init__(projection_mode=getattr(projection_mode, "value", projection_mode))


class SearchIndexerIndexProjection(_Model):
    def __init__(self, *, selectors: List[SearchIndexerIndexProjectionSelector],
                 parameters: Optional[SearchIndexerIndexProjectionsParameters] = None):
        super().__init__(selectors=selectors, parameters=parameters or SearchIndexerIndexProjectionsParameters())


SearchIndexerIndexProjections = SearchIndexerIndexProjection


class SearchIndexerSkillset(_Model):
    def __init__(self, *, name: str, skills: list, description: Optional[str] = None,
                 index_projection: Optional[SearchIndexerIndexProjection] = None, e_tag: Optional[str] = None, **kw):
        index_projection = index_projection or kw.pop("index_projections", None)
        super().__init__(name=name, skills=skills, description=description, index_projection=index_projection, **kw)


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("Enum", "Any", "Dict", "List", "Optional",
                                                                    "Sequence", "annotations")]
