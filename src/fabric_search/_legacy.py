"""Reads definitions that versions before 1.0 stored in the registry. They had the class names of the Azure
AI Search SDK (HnswAlgorithmConfiguration, SemanticPrioritizedFields, ...) and are converted when read;
nothing is rewritten in the database until the definition is saved again."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

_KINDS = {"FreshnessScoringFunction": "freshness", "MagnitudeScoringFunction": "magnitude",
          "DistanceScoringFunction": "distance", "TagScoringFunction": "tag"}


def _pick(d: Dict[str, Any], **names) -> Dict[str, Any]:
    """New name -> old name, leaving out what the old definition did not have."""
    return {new: d[old] for new, old in names.items() if d.get(old) is not None}


def _model(d: Optional[dict]) -> Dict[str, Any]:
    return _pick(d or {}, endpoint="resource_url", deployment="deployment_name", model="model_name",
                 dimensions="dimensions", api_version="api_version")


def _vectorizer(d: Optional[dict]) -> Optional[dict]:
    t = (d or {}).get("_type")
    if t is None:
        return None
    if t == "AzureOpenAIVectorizer":
        return {"_type": t, **_model(d["parameters"])}
    if t == "AIServicesVisionVectorizer":
        return {"_type": "AIVisionVectorizer", **_pick(d["ai_services_vision_parameters"], endpoint="resource_uri",
                                                       model_version="model_version", api_version="api_version")}
    if t == "AzureMachineLearningVectorizer":
        return {"_type": "AzureMLVectorizer", **_pick(d["aml_parameters"], url="scoring_uri", resource_id="resource_id")}
    if t == "WebApiVectorizer":
        return {"_type": t, **_pick(d["web_api_parameters"], url="url", http_headers="http_headers",
                                    resource_id="auth_resource_id")}
    raise ValueError(f"unknown vectorizer {t}")


def _compression(d: Optional[dict]) -> Optional[dict]:
    if d is None:
        return None
    ro = d.get("rescoring_options") or {}
    discard = ro.get("rescore_storage_method") == "discardOriginals"
    return {"_type": "VectorCompression", "kind": "binary" if d["kind"] == "binaryQuantization" else "scalar",
            "rescore": ro.get("enable_rescoring") is not False and not discard, "discard_originals": discard,
            **_pick(ro, oversampling="default_oversampling"), **_pick(d, truncate_dimensions="truncation_dimension")}


def _profiles(vs: Optional[dict]) -> List[dict]:
    vs = vs or {}

    def one(items, key, name, what):
        if name is None:
            return None
        found = next((x for x in vs.get(items) or [] if x[key] == name), None)
        if found is None:
            raise ValueError(f"the stored index definition names an unknown {what} {name!r}")
        return found

    out = []
    for p in vs.get("profiles") or []:
        algo = one("algorithms", "name", p["algorithm_configuration_name"], "algorithm")
        a = algo.get("parameters") or {}
        prof = {"_type": "VectorSearchProfile", "name": p["name"], "metric": a.get("metric", "cosine"),
                "exhaustive": algo["kind"] == "exhaustiveKnn", "build_effort": a.get("build_effort", "balanced"),
                "search_effort": a.get("search_effort", "balanced")}
        if algo["kind"] == "hnsw":
            ef = int(a.get("ef_search", 500))
            prof["search_effort"] = "fast" if ef <= 100 else "balanced" if ef <= 400 else "accurate"
        vec = _vectorizer(one("vectorizers", "vectorizer_name", p.get("vectorizer_name"), "vectorizer"))
        comp = _compression(one("compressions", "compression_name", p.get("compression_name"), "compression"))
        out.append({**prof, **({"vectorizer": vec} if vec else {}), **({"compression": comp} if comp else {})})
    return out


def _reranker(d: Optional[dict]) -> Optional[dict]:
    if d is None:
        return None
    out = {k: v for k, v in d.items() if k not in ("resource_url", "deployment_name", "stages")}
    out.update(_type="RerankerOptions", **_pick(d, endpoint="resource_url", deployment="deployment_name"))
    if d.get("stages"):
        out["stages"] = [_reranker(s) for s in d["stages"]]
    return out


def _semantic(d: dict) -> dict:
    pf = d["prioritized_fields"]
    out = {"_type": "SemanticConfiguration", "name": d["name"],
           "content_fields": [f["field_name"] for f in pf.get("content_fields") or []],
           "keywords_fields": [f["field_name"] for f in pf.get("keywords_fields") or []]}
    if pf.get("title_field"):
        out["title_field"] = pf["title_field"]["field_name"]
    if d.get("fabric_reranker"):
        out["reranker"] = _reranker(d["fabric_reranker"])
    return out


def _scoring(d: dict) -> dict:
    fns = []
    for f in d.get("functions") or []:
        p = {k: v for k, v in (f.get("parameters") or {}).items() if k != "_type"}
        beyond = p.pop("should_boost_beyond_range_by_constant", None)
        fns.append({"_type": "ScoringFunction", "kind": f.get("type") or _KINDS[f["_type"]], **p,
                    **_pick(f, field_name="field_name", boost="boost", interpolation="interpolation"),
                    **({"boost_beyond_range": True} if beyond else {})})
    out = {"_type": "ScoringProfile", "name": d["name"], "functions": fns,
           "function_aggregation": d.get("function_aggregation") or "sum"}
    if d.get("text_weights"):
        out["text_weights"] = d["text_weights"]["weights"]
    return out


def _analyzers(d: dict) -> List[dict]:
    def component(defs, name):
        c = next((x for x in d.get(defs) or [] if x["name"] == name), None)
        return name if c is None else {
            "_type": "AnalysisComponent", "kind": c["odata_kind"],
            "options": {k: v for k, v in c.items() if k not in ("_type", "name", "odata_kind")}}

    def built(kind, **options):
        return {"_type": "AnalysisComponent", "kind": kind, "options": {k: v for k, v in options.items() if v is not None}}

    out = []
    for a in d.get("analyzers") or []:
        t = a["_type"]
        if t == "CustomAnalyzer":
            tok = component("tokenizers", a["tokenizer_name"])
            filters = [component("token_filters", f) for f in a.get("token_filters") or []]
            chars = [component("char_filters", c) for c in a.get("char_filters") or []]
        else:
            chars = []
            stop = [built("stopwords", stopwords=a["stopwords"])] if a.get("stopwords") else []
            if t == "PatternAnalyzer":
                tok = built("pattern", pattern=a.get("pattern") or r"\W+")
                filters = (["lowercase"] if a.get("lower_case_terms") is not False else []) + stop
            elif t == "StopAnalyzer":
                tok, filters = "lowercase", stop or ["stopwords"]
            elif t == "LuceneStandardAnalyzer":
                tok, filters = built("standard", max_token_length=a.get("max_token_length") or 255), ["lowercase"] + stop
            else:
                raise ValueError(f"unknown analyzer type {t}")
        out.append({"_type": "CustomAnalyzer", "name": a["name"], "tokenizer": tok, "token_filters": filters,
                    "char_filters": chars})
    return out


_FIELD = ("name", "type", "key", "retrievable", "searchable", "filterable", "sortable", "facetable", "analyzer_name",
          "search_analyzer_name", "index_analyzer_name", "synonym_map_names", "vector_search_dimensions",
          "vector_search_profile_name", "permission_filter")


def _field(d: dict) -> dict:
    out = {"_type": "SearchField", **{k: d[k] for k in _FIELD if d.get(k) is not None}}
    if d.get("fields"):
        out["fields"] = [_field(f) for f in d["fields"]]
    return out


def upgrade_index(d: Any) -> Any:
    """The current form of a stored index definition."""
    if not isinstance(d, dict) or d.get("_type") != "SearchIndex" or "vector_profiles" in d:
        return d
    fields = [_field(f) for f in d["fields"]]
    declared = any(f.get("permission_filter") for f in fields)
    option = d.get("permission_filter_option")
    if option not in (None, "enabled" if declared else "disabled"):
        raise ValueError("permission_filter_option conflicts with the declared permission fields")
    out = {"_type": "SearchIndex", "name": d["name"], "fields": fields,
           "vector_profiles": _profiles(d.get("vector_search")), "scoring_profiles": [], "suggesters": [],
           "analyzers": _analyzers(d), "unlabeled_documents": d.get("fabric_sensitivity_label_unlabeled") or "allow",
           **_pick(d, default_scoring_profile="default_scoring_profile", source_table="fabric_source_table",
                   sensitivity_label_field="fabric_sensitivity_label_field", description="description", e_tag="e_tag")}
    ss = d.get("semantic_search") or {}
    out["semantic_configurations"] = [_semantic(c) for c in ss.get("configurations") or []]
    if ss.get("default_configuration_name"):
        out["default_semantic_configuration"] = ss["default_configuration_name"]
    out["scoring_profiles"] = [_scoring(p) for p in d.get("scoring_profiles") or []]
    out["suggesters"] = d.get("suggesters") or []
    if d.get("encryption_key"):
        out["encryption_key"] = {"_type": "EncryptionKey", **_pick(d["encryption_key"], vault_url="vault_uri",
                                                                   key_name="key_name", key_version="key_version")}
    return out


def _effort(v) -> Optional[str]:
    return v.get("kind") if isinstance(v, dict) else v


def upgrade(d: dict) -> dict:
    """The current form of any other stored object whose class no longer exists."""
    t = d["_type"]
    if t == "FabricSensitivityLabel":
        return {**d, "_type": "SensitivityLabel"}
    if t == "SearchIndexKnowledgeSource":
        p = d["search_index_parameters"]
        return {"_type": "KnowledgeSource", "kind": "searchIndex", "name": d["name"], "index_name": p["search_index_name"],
                "source_fields": [f["name"] if isinstance(f, dict) else f for f in p.get("source_data_fields") or []],
                **_pick(d, description="description"),
                **_pick(p, semantic_configuration_name="semantic_configuration_name")}
    if t in ("IndexedOneLakeKnowledgeSource", "AzureBlobKnowledgeSource"):      # their index is a normal index
        return {"_type": "KnowledgeSource", "kind": "searchIndex", "name": d["name"], "index_name": f"{d['name']}-index",
                "semantic_configuration_name": "ks-semantic", "source_fields": ["uid", "title", "chunk", "url"],
                **_pick(d, description="description")}
    if t == "RemoteSharePointKnowledgeSource":
        p = d.get("remote_share_point_parameters") or {}
        return {"_type": "KnowledgeSource", "kind": "sharePoint", "name": d["name"], **_pick(d, description="description"),
                **_pick(p, filter_expression="filter_expression", resource_metadata="resource_metadata",
                        entity_types="entity_types")}
    if t == "WebKnowledgeSource":
        p = d.get("web_parameters") or {}
        return {"_type": "KnowledgeSource", "kind": "web", "name": d["name"], **_pick(d, description="description"),
                **_pick(p, allowed_domains="allowed_domains", blocked_domains="blocked_domains")}
    raise ValueError(f"unknown stored definition type {t!r}")


def upgrade_knowledge_base(d: dict) -> dict:
    refs = d.get("knowledge_sources") or []
    if not any(isinstance(r, dict) for r in refs):
        return d
    out = {"_type": "KnowledgeBase", "name": d["name"], "knowledge_sources": [r["name"] for r in refs],
           "reasoning_effort": _effort(d.get("retrieval_reasoning_effort")) or "minimal",
           "output_mode": _effort(d.get("output_mode")) or "extractiveData",
           **_pick(d, description="description", retrieval_instructions="retrieval_instructions",
                   answer_instructions="answer_instructions")}
    if d.get("models"):
        p = d["models"][0].get("azure_open_ai_parameters") or d["models"][0]
        out["chat_model"] = {"_type": "AzureOpenAIChatModel", **{k: v for k, v in _model(p).items()
                                                                 if k in ("endpoint", "deployment", "api_version")}}
    return out
