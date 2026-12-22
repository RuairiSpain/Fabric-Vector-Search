"""Checks the arguments of SearchClient.search() against the index and turns them into an engine Plan."""
from __future__ import annotations

from numbers import Integral
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import odata as _odata
from .fields import columns, output_paths, retrievable_leaf
from .plan import MAX_TEXT_RECALL, MAX_VECTOR_RECALL, Plan, TextLeg, VectorLeg, oversampling_factor, recall_size
from ..indexes.models import _choice
from ..models import VectorQuery

SEARCH_ARGUMENTS = {
    "include_total_count", "filter", "order_by", "query_type", "search_fields", "search_mode",
    "semantic_configuration_name", "semantic_query", "select", "skip", "top", "vector_queries",
    "vector_filter_mode", "max_text_recall", "count_and_facet_mode", "debug", "page_size", "text_weight",
    "facets", "highlight_fields", "highlight_pre_tag", "highlight_post_tag", "scoring_profile",
    "scoring_parameters", "query_answer", "query_answer_count", "query_answer_threshold", "query_caption",
    "query_caption_highlight_enabled", "query_rewrites", "query_rewrites_count", "query_speller",
    "scoring_window", "mode", "semantic", "k_nearest_neighbors", "group_by",
}


def _csv(v: Union[None, str, Sequence[str]]) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    return [str(x).strip() for x in v]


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
    for part in str(v).split("|"):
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


def _apply_defaults(index, search_text, kw) -> Optional[str]:
    """Fill what the call leaves out from the index's search_defaults, and expand mode= into a text vector
    query. Returns the text of the keyword part."""
    d = index.search_defaults
    has_text = search_text not in (None, "", "*")
    mode, semantic = kw.pop("mode", None), kw.pop("semantic", None)
    k = kw.pop("k_nearest_neighbors", None)
    if mode is not None:
        _choice("mode", mode, ("hybrid", "vector", "keyword"))
        if mode != "keyword" and kw.get("vector_queries"):
            raise ValueError("give mode= or vector_queries=, not both")
        if mode != "keyword" and not has_text:
            raise ValueError(f"mode={mode!r} needs search_text")
    if semantic is not None:
        if kw.get("query_type") not in (None, "semantic" if semantic else "simple"):
            raise ValueError("semantic= conflicts with query_type=")
        kw["query_type"] = "semantic" if semantic else "simple"
    if d is not None:
        for name, value in (("top", d.top), ("select", d.select), ("group_by", d.group_by)):
            if kw.get(name) is None:
                kw[name] = value
        if has_text:
            if mode is None and not kw.get("vector_queries"):
                mode = d.mode
            if d.semantic and kw.get("query_type") is None:
                kw["query_type"] = "semantic"
        if k is None and d.k:
            depth = (int(kw.get("skip") or 0) + int(kw["top"])) * (4 if kw.get("group_by") else 1)
            k = min(MAX_VECTOR_RECALL, max(int(d.k), depth))
    if mode in ("hybrid", "vector"):
        kw["vector_queries"] = [VectorQuery(text=search_text, k_nearest_neighbors=k)]
        if mode == "vector":
            if kw.get("query_type") == "semantic" and not kw.get("semantic_query"):
                kw["semantic_query"] = search_text
            return None
    return search_text


def build_plan(index, search_text: Optional[str] = None, *, page_size: int = 50, max_window: int = 1000,
               _trusted_reranker_override: bool = False,
               synonym_maps: Optional[Dict[str, Any]] = None, **kw: Any) -> Plan:
    from .quantization import spec_for
    from .relevance import (parse_answer_option, parse_caption_option, parse_facet, parse_highlight_fields,
                            parse_scoring_parameters)
    unknown = set(kw) - SEARCH_ARGUMENTS
    if unknown:
        raise TypeError(f"search() got unexpected keyword arguments {sorted(unknown)}")
    search_text = _apply_defaults(index, search_text, kw)
    qt = _choice("query_type", kw.get("query_type") or "simple", ("simple", "full", "semantic"))
    syntax = "full" if qt == "full" else "simple"
    top = 50 if kw.get("top") is None else int(kw["top"])
    skip = int(kw.get("skip") or 0)
    if top < 1 or skip < 0:
        raise ValueError("top must be >= 1 and skip >= 0")
    if skip + top > max_window:
        raise ValueError(f"skip + top must be <= {max_window} (max_window); narrow with a filter instead of deep paging")
    window = skip + top
    group_by = kw.get("group_by") or None
    if group_by:
        gf = next((f for f in index.fields if f.name == group_by), None)
        if gf is None or gf.fields or gf.is_vector or gf.type.startswith("Collection("):
            raise ValueError(f"group_by needs a single-valued field of the index, not {group_by!r}")
        window = min(max_window, window * 4)        # several results can fall into one group
    order = parse_order_by(index, kw.get("order_by"), allow_score=True)
    sp = index.scoring_profile(kw.get("scoring_profile"))
    if sp is not None and sp.functions and not order:
        window = min(max_window, max(window, int(kw.get("scoring_window") or 200)))
    psize = int(kw.get("page_size") or page_size)
    if not 1 <= psize <= 1000:
        raise ValueError("page size must be 1..1000")

    # ---- filter (full OData: paths, lambdas, geo, search.ismatch)
    flt = compile_filter(index, kw.get("filter"))
    mode = _choice("vector_filter_mode", kw.get("vector_filter_mode") or "preFilter",
                   ("preFilter", "postFilter", "strictPostFilter"))

    # ---- scoring profile
    sparams = parse_scoring_parameters(kw.get("scoring_parameters"))
    fweights = dict(sp.text_weights) if sp is not None and sp.text_weights else None

    # ---- vector queries
    legs: List[VectorLeg] = []
    for vq in kw.get("vector_queries") or []:
        if not isinstance(vq, VectorQuery):
            raise TypeError("vector_queries items must be VectorQuery objects")
        k = recall_size(vq.k_nearest_neighbors, "k_nearest_neighbors", MAX_VECTOR_RECALL) \
            if vq.k_nearest_neighbors is not None else min(MAX_VECTOR_RECALL, max_window if order else window)
        oversampling = oversampling_factor(vq.oversampling) if vq.oversampling is not None else None
        own = compile_filter(index, vq.filter) if vq.filter else None
        fields = _csv(vq.fields) or [f.name for f in index.vector_fields()][:1]
        if not fields:
            raise ValueError("the index has no vector fields")
        for fname in fields:
            f = index.field(fname)
            if not f.is_vector:
                raise ValueError(f"{fname} is not a vector field")
            profile = index.vector_profile(f)
            cspec = spec_for(profile.compression)
            metric = profile.metric
            exhaustive = bool(vq.exhaustive) or bool(profile.exhaustive)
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
            leg = VectorLeg(name=f"v{len(legs)}", field=fname, vector=vq.vector,
                            k=k,
                            weight=1.0 if vq.weight is None else float(vq.weight),
                            exhaustive=exhaustive,
                            min_similarity=vq.min_similarity, min_search_score=vq.min_score,
                            effort=vq.effort or (None if profile.exhaustive else profile.search_effort),
                            nprobe=vq.nprobe, metric=metric, text=vq.text,
                            image_url=vq.image_url, image_b64=vq.image_base64,
                            filter=own, own_filter=vq.filter is not None, compression=cspec,
                            oversampling=oversampling,
                            dims=int(f.vector_search_dimensions))
            if leg.vector is not None and len(leg.vector) != f.vector_search_dimensions:
                raise ValueError(f"{fname}: query has {len(leg.vector)} dimensions, field has {f.vector_search_dimensions}")
            legs.append(leg)
    rewrites = parse_rewrites(kw.get("query_rewrites"), kw.get("query_rewrites_count"))
    rewrites = max([rewrites] + [parse_rewrites(vq.query_rewrites) for vq in kw.get("vector_queries") or []])

    # ---- text
    text = None
    sf = _csv(kw.get("search_fields")) or index.searchable_fields()
    smode = _choice("search_mode", kw.get("search_mode") or "any", ("any", "all"))
    recall = kw.get("max_text_recall")
    recall = (recall_size(recall, "max_text_recall", MAX_TEXT_RECALL) if recall is not None
              else min(MAX_TEXT_RECALL, max_window if order else max(window, 50)))
    if search_text not in (None, "", "*"):
        bad = [f for f in sf if f not in index.searchable_fields()]
        if bad:
            raise ValueError(f"fields are not searchable: {bad}")
        if not sf:
            raise ValueError("the index has no searchable fields; use vector_queries")
        text = text_leg_for(index, search_text, syntax=syntax, mode=smode, fields=sf, k=recall,
                            weight=float(kw.get("text_weight") or 1.0), synonym_maps=synonym_maps,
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
    if qt != "semantic" and (answers[0] or captions[0] or rewrites):
        raise ValueError("query_answer, query_caption and query_rewrites need query_type='semantic'")
    if qt == "semantic":
        semantic = index.semantic_configuration(kw.get("semantic_configuration_name"))
        if semantic is None:
            raise ValueError("query_type='semantic' needs a semantic configuration on the index")
        rq = kw.get("semantic_query") or (search_text if search_text not in (None, "*") else None) or \
            next((l.text for l in legs if l.text), None)
        if not rq:
            raise ValueError("semantic ranking needs query text (search_text or semantic_query)")
        if semantic.reranker is not None:
            configured_window = semantic.reranker.window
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

    speller = kw.get("query_speller")
    if speller not in (None, "none", "lexicon"):
        raise ValueError("query_speller must be 'lexicon' or 'none'")
    if order and not legs and text is None and (semantic is not None or (sp and sp.functions)):
        raise InvalidOrderBy("ordered browse does not support client relevance transforms")
    plan = Plan(index=index, vectors=legs, text=text, filter=flt, filter_mode=mode,
                window=skip + top if order and not group_by else window, skip=skip,
                top=top, page_size=psize, select=sel, include_total_count=bool(kw.get("include_total_count")),
                order_by=order, semantic=semantic, rerank_query=rq, rerank_window=rwin, debug=bool(kw.get("debug")),
                facets=facets, facet_mode=_choice(
                    "count_and_facet_mode", kw.get("count_and_facet_mode") or "countRetrievableResults",
                    ("countRetrievableResults", "countAllResults")),
                highlight=hl, scoring_profile=sp, scoring_params=sparams,
                captions=captions if captions[0] else None, answers=answers if answers[0] else None,
                rewrites=rewrites, rewrite_source=search_text if search_text not in (None, "", "*") else rq,
                speller=speller if speller == "lexicon" else None,
                search_text=search_text, query_syntax=syntax, search_fields=sf,
                rank_pool=max_window if order and (legs or text) else None, group_by=group_by)
    extra = []
    if semantic is not None:
        extra = semantic.field_names()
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
