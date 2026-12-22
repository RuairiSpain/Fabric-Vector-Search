"""Turns azure.search.documents-style search() arguments into an engine Plan.
Shared by the SearchClient and the reference server, so both validate identically."""
from __future__ import annotations

from numbers import Integral
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import odata as _odata
from .fields import columns, output_paths, retrievable_leaf
from .plan import MAX_TEXT_RECALL, MAX_VECTOR_RECALL, Plan, TextLeg, VectorLeg, oversampling_factor, recall_size
from ..models import (QueryType, SearchMode, SearchScoreThreshold, VectorFilterMode, VectorizableImageBinaryQuery,
                      VectorizableImageUrlQuery, VectorizableTextQuery, VectorizedQuery, VectorSimilarityThreshold)

KNOWN_KWARGS = {
    "include_total_count", "filter", "order_by", "query_type", "search_fields", "search_mode",
    "semantic_configuration_name", "semantic_query", "select", "skip", "top", "vector_queries",
    "vector_filter_mode", "hybrid_search", "debug", "fabric_page_size", "fabric_text_weight",
    "facets", "highlight_fields", "highlight_pre_tag", "highlight_post_tag", "scoring_profile",
    "scoring_parameters", "query_answer", "query_answer_count", "query_answer_threshold", "query_caption",
    "query_caption_highlight_enabled", "query_rewrites", "query_rewrites_count", "query_speller", "query_language",
    "fabric_scoring_window",
}
IGNORED_KWARGS = {"session_id", "minimum_coverage", "semantic_error_mode", "semantic_max_wait_in_milliseconds",
                  "scoring_statistics", "api_version", "headers", "timeout", "debug_mode", "semantic_fields"}


def _csv(v: Union[None, str, Sequence[str]]) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    return [str(x).strip() for x in v]


def _val(x):
    return getattr(x, "value", x)


def _metric(index, field) -> str:
    _, algo, _, _ = index.profile_for(field)
    return _val(getattr(getattr(algo, "parameters", None), "metric", "cosine"))


def _algo_kind(index, field) -> str:
    _, algo, _, _ = index.profile_for(field)
    return _val(getattr(algo, "kind", None)) or "hnsw"


def _default_effort(index, field) -> Optional[str]:
    from ..indexes.models import hnsw_to_effort
    _, algo, _, _ = index.profile_for(field)
    kind = _val(getattr(algo, "kind", None))
    if kind == "hnsw":
        return hnsw_to_effort(int(getattr(algo.parameters, "ef_search", 500)))
    if kind == "fabricIvfEmeans":
        return algo.parameters.search_effort
    return None


def compile_filter(index, text) -> Optional[_odata.Node]:
    node = _odata.parse(text)
    if node is not None:
        _odata.check(node, index)
    return node


class InvalidOrderBy(ValueError):
    """Invalid sort input type, clause, or field."""


_SCORE_ALIASES = ("search.score()", "search.score")


def order_clauses(order_by, *, search=False):
    if order_by is None:
        return []
    if not isinstance(order_by, Sequence) or isinstance(order_by, (bytes, bytearray, memoryview)):
        raise InvalidOrderBy("order_by must be a comma-separated string or a sequence of strings")
    clauses = order_by.split(",") if isinstance(order_by, str) else order_by
    result = []
    for clause in clauses:
        parts = clause.split() if isinstance(clause, str) else []
        if not 1 <= len(parts) <= 2 or (len(parts) == 2 and parts[1].lower() not in ("asc", "desc")):
            raise InvalidOrderBy("order_by clauses must be a field optionally followed by asc or desc")
        name, direction = parts[0], parts[1].lower() if len(parts) == 2 else None
        if search and name in _SCORE_ALIASES and direction == "asc":
            raise InvalidOrderBy("search score ordering only supports default relevance (descending)")
        result.append((name, direction))
    return result


def parse_order_by(index, order_by: Optional[Union[str, Sequence[str]]], *,
                   allow_score: bool = False) -> List[Tuple[str, bool]]:
    from .._engines.kql import q
    from ..indexes.models import KQL_TYPES
    order = []
    for name, direction in order_clauses(order_by, search=allow_score):
        if allow_score and name in _SCORE_ALIASES:
            continue
        try:
            field = index.field(name)
        except KeyError:
            raise InvalidOrderBy(f"unknown sort field: {name}") from None
        if not field.sortable:
            raise InvalidOrderBy(f"{name} is not sortable")
        if (not retrievable_leaf(index, name) or field.fields or field.is_vector
                or name.startswith(("fvs_", "@search."))
                or KQL_TYPES.get(field.type, "dynamic") == "dynamic"):
            raise InvalidOrderBy(f"{name} is not a retrievable scalar sort field")
        try:
            q(name)
        except ValueError as e:
            raise InvalidOrderBy("invalid sort field identifier") from e
        order.append((field.name, direction == "desc"))
    return order


def parse_rewrites(v, count=None) -> int:
    if not v:
        return 0
    kind, n = None, int(count or 10)
    for part in str(_val(v)).split("|"):
        part = part.strip()
        if part.startswith("count-"):
            n = int(part[6:])
        elif part:
            kind = part
    if kind in (None, "none"):
        return 0
    if kind != "generative":
        raise ValueError("query_rewrites must be 'generative' (with |count-N)")
    if not 1 <= n <= 10:
        raise ValueError("query rewrite count must be 1..10")
    return n


def text_leg_for(index, text: str, *, syntax: str, mode: str, fields: List[str], k: int, weight: float,
                 synonym_maps, field_weights, name: str = "kw") -> Optional[TextLeg]:
    from .lucene import compile_query
    tq = compile_query(index, text, syntax=syntax, mode=mode, fields=fields, synonym_maps=synonym_maps)
    if tq.is_empty or (not tq.scoring and not tq.prefixes and not tq.has_predicate()):
        return None
    return TextLeg(terms=list(tq.scoring), fields=fields, k=k, mode=mode, weight=weight, query=tq, name=name,
                   field_weights=field_weights, source_text=text)


def build_plan(index, search_text: Optional[str] = None, *, page_size: int = 50, max_window: int = 1000,
               _trusted_reranker_override: bool = False,
               synonym_maps: Optional[Dict[str, Any]] = None, **kw: Any) -> Plan:
    from .quantization import spec_for
    from .relevance import (parse_answer_option, parse_caption_option, parse_facet, parse_highlight_fields,
                            parse_scoring_parameters)
    unknown = set(kw) - KNOWN_KWARGS - IGNORED_KWARGS
    if unknown:
        raise TypeError(f"search() got unexpected keyword arguments {sorted(unknown)}")
    qt = QueryType(kw.get("query_type") or "simple")
    syntax = "full" if qt == QueryType.FULL else "simple"
    top = 50 if kw.get("top") is None else int(kw["top"])
    skip = int(kw.get("skip") or 0)
    if top < 1 or skip < 0:
        raise ValueError("top must be >= 1 and skip >= 0")
    if skip + top > max_window:
        raise ValueError(f"skip + top must be <= {max_window} (fabric max_window); narrow with a filter instead of deep paging")
    window = skip + top
    order = parse_order_by(index, kw.get("order_by"), allow_score=True)
    sp = index.scoring_profile(kw.get("scoring_profile"))
    if sp is not None and sp.functions and not order:
        window = min(max_window, max(window, int(kw.get("fabric_scoring_window") or 200)))
    psize = int(kw.get("fabric_page_size") or page_size)
    if not 1 <= psize <= 1000:
        raise ValueError("page size must be 1..1000")

    # ---- filter (full OData: paths, lambdas, geo, search.ismatch)
    flt = compile_filter(index, kw.get("filter"))
    mode = VectorFilterMode(kw.get("vector_filter_mode") or "preFilter").value

    # ---- scoring profile
    sparams = parse_scoring_parameters(kw.get("scoring_parameters"))
    fweights = dict(sp.text_weights.weights) if sp is not None and sp.text_weights else None

    # ---- vector queries
    legs: List[VectorLeg] = []
    for vq in kw.get("vector_queries") or []:
        if not isinstance(vq, (VectorizedQuery, VectorizableTextQuery, VectorizableImageUrlQuery,
                               VectorizableImageBinaryQuery)):
            raise TypeError("vector_queries items must be VectorizedQuery, VectorizableTextQuery, "
                            "VectorizableImageUrlQuery or VectorizableImageBinaryQuery")
        k = recall_size(vq.k_nearest_neighbors, "k_nearest_neighbors", MAX_VECTOR_RECALL) \
            if vq.k_nearest_neighbors is not None else min(MAX_VECTOR_RECALL, max_window if order else window)
        oversampling = oversampling_factor(vq.oversampling) if vq.oversampling is not None else None
        own = compile_filter(index, vq.filter_override) if vq.filter_override else None
        fields = _csv(vq.fields) or [f.name for f in index.vector_fields()][:1]
        if not fields:
            raise ValueError("the index has no vector fields")
        for fname in fields:
            f = index.field(fname)
            if not f.is_vector:
                raise ValueError(f"{fname} is not a vector field")
            _, _, _, comp = index.profile_for(f)
            cspec = spec_for(comp)
            metric = _metric(index, f)
            exhaustive = bool(vq.exhaustive) or _algo_kind(index, f) == "exhaustiveKnn"
            if metric not in ("cosine", "euclidean", "dotProduct"):
                raise ValueError(f"{fname}: unsupported vector metric {metric!r}")
            if cspec is not None:
                if metric == "euclidean" or cspec.kind == "binary" and metric != "cosine":
                    raise ValueError(f"{fname}: compression does not support {metric}")
                if exhaustive and cspec.discard_originals:
                    raise ValueError(f"{fname}: exhaustive search requires retained original vectors")
                if not exhaustive and mode != "preFilter" and (flt is not None or own is not None):
                    raise ValueError(f"{fname}: filtered compressed search requires preFilter")
                if oversampling is not None and (exhaustive or not cspec.rescore):
                    raise ValueError(f"{fname}: oversampling requires non-exhaustive rescoring")
            if oversampling is not None and cspec is None:
                raise ValueError(f"oversampling needs a compressed vector field; {fname} has no compression")
            thr = vq.threshold
            leg = VectorLeg(name=f"v{len(legs)}", field=fname, vector=getattr(vq, "vector", None),
                            k=k,
                            weight=1.0 if vq.weight is None else float(vq.weight),
                            exhaustive=exhaustive,
                            min_similarity=thr.value if isinstance(thr, VectorSimilarityThreshold) else None,
                            min_search_score=thr.value if isinstance(thr, SearchScoreThreshold) else None,
                            effort=vq.fabric_effort or _default_effort(index, f), nprobe=vq.fabric_nprobe,
                            metric=metric, text=getattr(vq, "text", None),
                            image_url=getattr(vq, "url", None), image_b64=getattr(vq, "base64_image", None),
                            filter=own, own_filter=vq.filter_override is not None, compression=cspec,
                            oversampling=oversampling,
                            dims=int(f.vector_search_dimensions))
            if leg.vector is not None and len(leg.vector) != f.vector_search_dimensions:
                raise ValueError(f"{fname}: query has {len(leg.vector)} dimensions, field has {f.vector_search_dimensions}")
            legs.append(leg)
    rewrites = parse_rewrites(kw.get("query_rewrites"), kw.get("query_rewrites_count"))
    if any(getattr(vq, "query_rewrites", None) for vq in (kw.get("vector_queries") or [])):
        rewrites = max([rewrites] + [parse_rewrites(getattr(vq, "query_rewrites", None))
                                     for vq in kw.get("vector_queries") or []])

    # ---- text
    text = None
    sf = _csv(kw.get("search_fields")) or index.searchable_fields()
    smode = SearchMode(kw.get("search_mode") or "any").value
    hs = kw.get("hybrid_search")
    recall = getattr(hs, "max_text_recall_size", None) if hs is not None else None
    recall = (recall_size(recall, "max_text_recall_size", MAX_TEXT_RECALL) if recall is not None
              else min(MAX_TEXT_RECALL, max_window if order else max(window, 50)))
    if search_text not in (None, "", "*"):
        bad = [f for f in sf if f not in index.searchable_fields()]
        if bad:
            raise ValueError(f"fields are not searchable: {bad}")
        if not sf:
            raise ValueError("the index has no searchable fields; use vector_queries")
        text = text_leg_for(index, search_text, syntax=syntax, mode=smode, fields=sf, k=recall,
                            weight=float(kw.get("fabric_text_weight") or 1.0), synonym_maps=synonym_maps,
                            field_weights=fweights)

    # ---- select / order
    requested = _csv(kw.get("select"))
    out_sel = output_paths(index, requested or None, include_vectors=bool(requested))
    sel = columns(out_sel)

    # ---- facets / highlights
    facets = [parse_facet(x, index) for x in (kw.get("facets") or [])]
    for spec in facets:
        if not retrievable_leaf(index, spec.field):
            raise ValueError(f"facet field {spec.field} is not retrievable")
    hl = None
    if kw.get("highlight_fields"):
        hf = parse_highlight_fields(kw["highlight_fields"])
        for name, _ in hf:
            if name not in index.searchable_fields():
                raise ValueError(f"highlight field {name} is not searchable")
            if not retrievable_leaf(index, name):
                raise ValueError(f"highlight field {name} is not retrievable")
        hl = (hf, kw.get("highlight_pre_tag") or "<em>", kw.get("highlight_post_tag") or "</em>")

    # ---- semantic: reranker, captions, answers, rewrites
    semantic, rq, rwin = None, None, 50
    answers = parse_answer_option(kw.get("query_answer"))
    if kw.get("query_answer_count") and answers[0]:
        answers = (answers[0], int(kw["query_answer_count"]), answers[2])
    if kw.get("query_answer_threshold") is not None and answers[0]:
        answers = (answers[0], answers[1], float(kw["query_answer_threshold"]))
    captions = parse_caption_option(kw.get("query_caption"))
    if kw.get("query_caption_highlight_enabled") is not None and captions[0]:
        captions = (captions[0], bool(kw["query_caption_highlight_enabled"]))
    if qt != QueryType.SEMANTIC and (answers[0] or captions[0] or rewrites):
        raise ValueError("query_answer, query_caption and query_rewrites need query_type='semantic'")
    if qt == QueryType.SEMANTIC:
        semantic = index.semantic_configuration(kw.get("semantic_configuration_name"))
        if semantic is None:
            raise ValueError("query_type='semantic' needs a semantic configuration on the index")
        rq = kw.get("semantic_query") or (search_text if search_text not in (None, "*") else None) or \
            next((l.text for l in legs if l.text), None)
        if not rq:
            raise ValueError("semantic ranking needs query text (search_text or semantic_query)")
        if semantic.fabric_reranker is not None:
            configured_window = semantic.fabric_reranker.window
            if (isinstance(configured_window, Integral) and not isinstance(configured_window, bool)
                    and configured_window > 0):
                rwin = int(configured_window)
            elif _trusted_reranker_override:
                # The selected callable does not need the dormant built-in model's window.
                rwin = min(rwin, max_window)
            else:
                raise ValueError("reranker window must be a positive integer")
        # like the AI Search semantic ranker: rerank the top rwin retrieved results, then page
        window = min(max_window, max(window, rwin))

    speller = _val(kw.get("query_speller"))
    if speller not in (None, "none", "lexicon"):
        raise ValueError("query_speller must be 'lexicon' or 'none'")
    if order and not legs and text is None and (semantic is not None or (sp and sp.functions)):
        raise InvalidOrderBy("ordered browse does not support client relevance transforms")
    plan = Plan(index=index, vectors=legs, text=text, filter=flt, filter_mode=mode,
                window=skip + top if order else window, skip=skip,
                top=top, page_size=psize, select=sel, include_total_count=bool(kw.get("include_total_count")),
                order_by=order, semantic=semantic, rerank_query=rq, rerank_window=rwin, debug=bool(kw.get("debug")),
                facets=facets, facet_mode=_val(getattr(hs, "count_and_facet_mode", None)) or "countRetrievableResults",
                highlight=hl, scoring_profile=sp, scoring_params=sparams,
                captions=captions if captions[0] else None, answers=answers if answers[0] else None,
                rewrites=rewrites, rewrite_source=search_text if search_text not in (None, "", "*") else rq,
                speller=speller if speller == "lexicon" else None,
                search_text=search_text, query_syntax=syntax, search_fields=sf,
                rank_pool=max_window if order and (legs or text) else None)
    extra = []
    if semantic is not None:
        pf = semantic.prioritized_fields
        extra = [f.field_name for f in ([pf.title_field] if pf.title_field else []) + pf.content_fields + pf.keywords_fields]
        for name in extra:
            if not retrievable_leaf(index, name):
                raise ValueError(f"semantic field {name} is not retrievable")
        if plan.answers and not index.key_field.retrievable:
            raise ValueError("semantic answers require a retrievable key")
    if hl is not None:
        extra += [name for name, _ in hl[0]]
    if plan.client_order:
        from .relevance import profile_function_fields
        scoring_fields = profile_function_fields(sp) if plan.scoring_functions else []
        if any(not retrievable_leaf(index, field) for field in scoring_fields):
            raise InvalidOrderBy("ordered search requires retrievable scoring function fields")
        extra += scoring_fields
        plan.sort_select = list(dict.fromkeys(name for name, _ in order))
    extra = [c.split("/")[0] for c in extra]
    plan.select = sel + [c for c in dict.fromkeys(extra) if c not in sel]
    if plan.client_order:
        plan.fetch_from, plan.fetch_count = 0, plan.rank_pool
    elif semantic is not None:
        plan.fetch_from, plan.fetch_count = 0, max(rwin, min(window, skip + psize))
    else:
        plan.fetch_from, plan.fetch_count = skip, min(psize, top)
    plan._output_select = out_sel
    plan.validate_recall()
    return plan
