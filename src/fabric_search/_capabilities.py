"""Operator-owned capability profile; never read it from request or registry data."""
from __future__ import annotations

import os
import re

from .exceptions import PreviewFeatureNotAvailable
from ._features import FEATURE_AVAILABILITY_BY_BACKEND, PREVIEW_OPT_IN

PREVIEW_ENV = "FABRIC_VECSEARCH_ENABLE_PREVIEW"


def preview_enabled() -> bool:
    return os.environ.get(PREVIEW_ENV) == "1"


def require_preview(feature: str, *, enabled: bool) -> None:
    if not enabled:
        raise PreviewFeatureNotAvailable(feature, PREVIEW_OPT_IN[feature],
                                         f"Set {PREVIEW_ENV}=1 before constructing the client or starting the app.",
                                         opt_in_required=True)


def check_pipeline_target(engine):
    from ._engines.engine import EndpointEngine, EventhouseEngine, LocalEngine
    modes = FEATURE_AVAILABILITY_BY_BACKEND
    backend = ("local" if isinstance(engine, LocalEngine) else
               "eventhouse" if isinstance(engine, EventhouseEngine) else
               "hosted" if isinstance(engine, EndpointEngine) else None)
    if backend is None or modes[backend]["sdk_indexer_pipeline"] == "unavailable":
        raise PreviewFeatureNotAvailable("SDK indexer writes to this target", 2,
                                         "Only in-process LocalEngine targets support this pipeline.")


class _Profiled:
    def _capture_profile(self):
        if not hasattr(self, "_preview_enabled"):
            self._preview_enabled = preview_enabled()

    @classmethod
    def _from_profile(cls, enabled, *args, **kwargs):
        # Internal composition only: never consume the profile from constructor or request kwargs.
        client = cls.__new__(cls)
        client._preview_enabled = enabled
        client.__init__(*args, **kwargs)
        return client


def filter_features(node):
    from ._query.odata import text_predicates
    return ("query_type=full",) if any(p.query_type == "full" for p in text_predicates(node)) else ()


_HOSTED_FILTER_TOKENS = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|[\w.]+|[^\s]")
_ODATA_STRING = re.compile(r"'(?:[^']|'')*'")


def hosted_filter_features(value):
    """Inspect only the explicit text-predicate calls; leave other syntax to the service."""
    if not isinstance(value, str):
        from ._query.odata import parse
        return filter_features(parse(value))
    tokens = _HOSTED_FILTER_TOKENS.findall(value)
    # Record argument boundaries for explicit match calls in one pass, even if nested.
    calls = []
    full = False
    for pos, token in enumerate(tokens):
        if token == "(":
            is_match = pos > 0 and tokens[pos - 1].lower() in ("search.ismatch", "search.ismatchscoring")
            calls.append((0, pos + 1) if is_match else None)
            continue
        if not calls or token not in (",", ")"):
            continue
        call = calls[-1]
        if call is not None:
            arg, start = call
            if arg == 2:
                if pos != start + 1 or not _ODATA_STRING.fullmatch(tokens[start]):
                    raise ValueError("hosted search.ismatch query type must be a string literal")
                syntax = tokens[start][1:-1].lower()
                # Other literal modes are service-owned. Match full conservatively if
                # a service trims the argument before interpreting it.
                full |= syntax.strip() == "full"
            calls[-1] = (arg + 1, pos + 1)
        if token == ")":
            calls.pop()
    if any(call is not None for call in calls):
        raise ValueError("cannot determine hosted search.ismatch query type")
    return ("query_type=full",) if full else ()


def search_features(kw, *, index=None, hosted=False, plan=None):
    """Identify executed options, not the presence of semantic/vector models in a stored schema."""
    from ._query.odata import parse
    from ._query.plan_builder import parse_rewrites
    from ._query.relevance import parse_answer_option, parse_caption_option
    from .models import QueryType

    def value(name):
        v = kw.get(name)
        return getattr(v, "value", v)

    vectors = kw.get("vector_queries") or ()
    speller = plan.speller if plan is not None else value("query_speller")
    if speller not in (None, "none", "lexicon"):
        raise ValueError("query_speller must be 'lexicon' or 'none'")
    if speller == "lexicon":
        yield "query_speller"
    query_type = QueryType(value("query_type") or "simple")
    if query_type == QueryType.FULL:
        yield "query_type=full"
    if parse_answer_option(kw.get("query_answer"))[0]:
        yield "semantic_answers"
    if parse_caption_option(kw.get("query_caption"))[0]:
        yield "semantic_captions"
    if (parse_rewrites(kw.get("query_rewrites"), kw.get("query_rewrites_count"))
            or any(parse_rewrites(getattr(v, "query_rewrites", None)) for v in vectors)):
        yield "query_rewrites"
    if query_type == QueryType.SEMANTIC or (hosted and (value("semantic_query") or
                                                       value("semantic_configuration_name"))):
        yield "semantic_reranking"
    if ((plan is not None and plan.scoring_profile is not None)
            or (hosted and (kw.get("scoring_profile") or (index is not None and index.default_scoring_profile)))):
        yield "scoring_profile"
    if hosted and kw.get("scoring_parameters"):
        yield "scoring_parameters"
    if plan is not None:
        for leg in plan.vectors:
            if leg.vector is None:
                yield ("vectorizable_image_query" if leg.image_url or leg.image_b64 else "vectorizable_text_query")
        filters = [plan.filter, *(leg.filter for leg in plan.vectors)]
        classify_filter = filter_features
    else:
        for v in vectors:
            if getattr(v, "kind", None) == "text":
                yield "vectorizable_text_query"
            elif getattr(v, "kind", None) in ("imageUrl", "imageBinary"):
                yield "vectorizable_image_query"
        filters = [kw.get("filter"), *(getattr(v, "filter_override", None) for v in vectors)]
        classify_filter = hosted_filter_features if hosted else lambda value: filter_features(parse(value))
    for value in filters:
        yield from classify_filter(value)


def require_search_preview(kw, *, enabled, index=None, hosted=False, plan=None):
    if not enabled:
        # Classify completely before picking a denial, so invalid options keep validation errors.
        for feature in tuple(search_features(kw, index=index, hosted=hosted, plan=plan)):
            require_preview(feature, enabled=enabled)


def check_search_continuation(link, *, enabled):
    if enabled or not link:
        return
    from urllib.parse import parse_qsl, urlsplit
    # A same-origin service cursor can contain new query options as well as an opaque cursor.
    import json
    from ._rest import SCALARS, from_rest_body

    keys = {v.lower(): v for v in SCALARS.values()}
    keys.update(queryrewrites="queryRewrites", scoringparameters="scoringParameters")
    for key, value in parse_qsl(urlsplit(link).query, keep_blank_values=True):
        key = key.lower().lstrip("$")
        if key == "vectorqueries":
            body = {"vectorQueries": json.loads(value)}
        elif key in ("answers", "captions", "filter", "speller", "querytype", "queryrewrites",
                     "semanticquery", "semanticconfiguration", "scoringprofile", "scoringparameters"):
            body = {keys.get(key, key): value}
        else:
            continue
        _, opts = from_rest_body(body)
        require_search_preview(opts, enabled=False, hosted=True)
