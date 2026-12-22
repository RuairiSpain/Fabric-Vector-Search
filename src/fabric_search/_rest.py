"""Azure AI Search REST JSON <-> SDK keywords (docs/search request body).
Used by endpoint mode (client side) and by the reference server (server side)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from ._query.plan import MAX_TEXT_RECALL, MAX_VECTOR_RECALL, oversampling_factor, recall_size
from .models import (HybridSearch, SearchScoreThreshold, VectorizableImageBinaryQuery, VectorizableImageUrlQuery,
                     VectorizableTextQuery, VectorizedQuery, VectorSimilarityThreshold)

# SDK keyword <-> AI Search REST property (2025 API names)
SCALARS = {"filter": "filter", "search_mode": "searchMode", "query_type": "queryType",
           "semantic_configuration_name": "semanticConfiguration", "semantic_query": "semanticQuery",
           "vector_filter_mode": "vectorFilterMode", "include_total_count": "count", "skip": "skip", "top": "top",
           "scoring_profile": "scoringProfile", "highlight_pre_tag": "highlightPreTag",
           "highlight_post_tag": "highlightPostTag", "query_speller": "speller", "query_language": "queryLanguage"}
LISTS = {"search_fields": "searchFields", "select": "select", "order_by": "orderby", "highlight_fields": "highlight"}


def _csv(v):
    if v is None:
        return None
    return v if isinstance(v, str) else ",".join(v)


def _thr_to(t):
    if t is None:
        return None
    return {"kind": t.kind.value, "value": t.value}


def _thr_from(d):
    if not d:
        return None
    return VectorSimilarityThreshold(value=d["value"]) if d["kind"] == "vectorSimilarity" else SearchScoreThreshold(value=d["value"])


def to_rest_body(search_text: Optional[str], kw: Dict[str, Any], page_size: int) -> Dict[str, Any]:
    b: Dict[str, Any] = {}
    if search_text is not None:
        b["search"] = search_text
    for k, rk in SCALARS.items():
        if kw.get(k) is not None and k != "top":
            v = kw[k]
            b[rk] = getattr(v, "value", v)
    for k, rk in LISTS.items():
        if kw.get(k):
            b[rk] = _csv(kw[k])
    if kw.get("facets"):
        b["facets"] = list(kw["facets"])
    if kw.get("scoring_parameters"):
        b["scoringParameters"] = list(kw["scoring_parameters"])
    ans = kw.get("query_answer")
    if ans:
        ans = str(getattr(ans, "value", ans))
        if kw.get("query_answer_count"):
            ans += f"|count-{int(kw['query_answer_count'])}"
        if kw.get("query_answer_threshold") is not None:
            ans += f"|threshold-{float(kw['query_answer_threshold'])}"
        b["answers"] = ans
    cap = kw.get("query_caption")
    if cap:
        cap = str(getattr(cap, "value", cap))
        if kw.get("query_caption_highlight_enabled") is not None:
            cap += f"|highlight-{str(bool(kw['query_caption_highlight_enabled'])).lower()}"
        b["captions"] = cap
    rw = kw.get("query_rewrites")
    if rw:
        rw = str(getattr(rw, "value", rw))
        if kw.get("query_rewrites_count"):
            rw += f"|count-{int(kw['query_rewrites_count'])}"
        b["queryRewrites"] = rw
    if kw.get("debug"):
        b["debug"] = "all"
    hs = kw.get("hybrid_search")
    if hs is not None:
        hybrid = {}
        if hs.count_and_facet_mode:
            hybrid["countAndFacetMode"] = getattr(hs.count_and_facet_mode, "value", hs.count_and_facet_mode)
        if hs.max_text_recall_size is not None:
            hybrid["maxTextRecallSize"] = recall_size(hs.max_text_recall_size, "max_text_recall_size", MAX_TEXT_RECALL)
        if hybrid:
            b["hybridSearch"] = hybrid
    top = 50 if kw.get("top") is None else kw["top"]
    b["top"] = top
    vqs = []
    for vq in kw.get("vector_queries") or []:
        d: Dict[str, Any] = {"kind": vq.kind}
        if vq.kind == "vector":
            d["vector"] = list(vq.vector)
        elif vq.kind == "text":
            d["text"] = vq.text
            if getattr(vq, "query_rewrites", None):
                d["queryRewrites"] = vq.query_rewrites
        elif vq.kind == "imageUrl":
            d["url"] = vq.url
        else:
            d["base64Image"] = vq.base64_image
        for k, rk in (("fields", "fields"), ("exhaustive", "exhaustive"),
                      ("weight", "weight"), ("filter_override", "filterOverride"),
                      ("fabric_effort", "fabricEffort"), ("fabric_nprobe", "fabricNprobe")):
            if getattr(vq, k, None) is not None:
                d[rk] = getattr(vq, k)
        if vq.threshold is not None:
            d["threshold"] = _thr_to(vq.threshold)
        if vq.k_nearest_neighbors is not None:
            d["k"] = recall_size(vq.k_nearest_neighbors, "k_nearest_neighbors", MAX_VECTOR_RECALL)
        if vq.oversampling is not None:
            d["oversampling"] = oversampling_factor(vq.oversampling)
        vqs.append(d)
    if vqs:
        b["vectorQueries"] = vqs
    return b


def from_rest_body(b: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    kw: Dict[str, Any] = {}
    for k, rk in list(SCALARS.items()) + list(LISTS.items()):
        if b.get(rk) is not None:
            kw[k] = b[rk]
    if b.get("facets"):
        kw["facets"] = list(b["facets"])
    if b.get("scoringParameters"):
        kw["scoring_parameters"] = list(b["scoringParameters"])
    if b.get("answers"):
        kw["query_answer"] = b["answers"]
    if b.get("captions"):
        kw["query_caption"] = b["captions"]
    if b.get("queryRewrites"):
        kw["query_rewrites"] = b["queryRewrites"]
    if b.get("debug") not in (None, "disabled"):
        kw["debug"] = True
    if b.get("hybridSearch"):
        kw["hybrid_search"] = HybridSearch(max_text_recall_size=b["hybridSearch"].get("maxTextRecallSize"),
                                           count_and_facet_mode=b["hybridSearch"].get("countAndFacetMode"))
    vqs = []
    for d in b.get("vectorQueries") or []:
        common = dict(k_nearest_neighbors=d.get("k"), fields=d.get("fields"), exhaustive=d.get("exhaustive"),
                      weight=d.get("weight"), threshold=_thr_from(d.get("threshold")), oversampling=d.get("oversampling"),
                      filter_override=d.get("filterOverride"), fabric_effort=d.get("fabricEffort"),
                      fabric_nprobe=d.get("fabricNprobe"))
        if d["kind"] == "vector":
            vqs.append(VectorizedQuery(vector=d["vector"], **common))
        elif d["kind"] == "text":
            vqs.append(VectorizableTextQuery(text=d["text"], query_rewrites=d.get("queryRewrites"), **common))
        elif d["kind"] == "imageUrl":
            vqs.append(VectorizableImageUrlQuery(url=d["url"], **common))
        elif d["kind"] == "imageBinary":
            vqs.append(VectorizableImageBinaryQuery(base64_image=d["base64Image"], **common))
        else:
            raise ValueError(f"unknown vector query kind {d['kind']!r}")
    if vqs:
        kw["vector_queries"] = vqs
    return b.get("search"), kw
