"""SearchClient, SearchItemPaged and IndexDocumentsBatch."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import secrets
import threading
import time
import zlib
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union  # noqa: F401

from ._query.ai import QueryVectorizer, SemanticReranker
from ._engines.engine import EventhouseEngine, _all_fields, _ms
from .exceptions import ClientAuthenticationError, ResourceNotFoundError
from ._query.fields import columns, output_paths, project as _project, retrievable_leaf
from ._http import HttpPipeline
from ._engines.kql import prepare_search_filters
from ._engines.kusto import KustoConnection
from ._query.plan import Plan, RankedResult, order_hits
from ._query.plan_builder import InvalidOrderBy, build_plan, compile_filter, parse_order_by
from .identity import OnBehalfOf, wrap
from .indexes.models import SearchIndex
from .models import IndexingResult



@dataclass(frozen=True)
class _ReadPolicy:
    qsa: Optional[str] = field(default=None, repr=False)
    cred: Any = field(default=None, repr=False)
    elevated: bool = False
    security: Any = field(default=None, repr=False)
    protected: bool = False


class _Runtime:
    """Everything a client needs to run requests; shared by the sync and async clients."""

    def __init__(self, endpoint: str, credential, *, database: Optional[str] = None, audience: Optional[str] = None,
                 on_behalf_of: Optional[OnBehalfOf] = None,
                 transport: Optional[Callable] = None, retry_total: int = 3, connection_timeout: float = 30.0,
                 fabric_engine=None, vectorizer: Optional[Callable] = None, reranker: Optional[Callable] = None,
                 results_cache_max_age: Optional[str] = None, application_name: str = "fabric-search",
                 fabric_llm: Optional[Callable] = None, image_vectorizer: Optional[Callable] = None,
                 fabric_identity_resolver: Optional[Callable] = None, fabric_permission_enforcement: str = "strict",
                 fabric_allow_elevated_read: bool = False, fabric_rbac_scope_resolver: Optional[Callable] = None,
                 fabric_sensitivity_labels: Optional[Sequence[Any]] = None, fabric_key_wrapper=None,
                 fabric_allow_key_initialization: bool = False,
                 fabric_require_delegated_identity: bool = False,
                 fabric_allowed_vectorizer_destinations=None,
                 **_ignored):
        self.endpoint = endpoint
        self.cred = wrap(credential)
        self.obo = on_behalf_of
        self.http = HttpPipeline(timeout=connection_timeout, retries=retry_total, transport=transport)
        if fabric_engine is not None:
            self.engine = fabric_engine
        else:
            if not database:
                raise ValueError("database= is required (the KQL database that holds the index)")
            conn = KustoConnection(endpoint, database, self.cred, self.http, audience, application_name)
            self.engine = EventhouseEngine(conn, results_cache_max_age=results_cache_max_age,
                                           key_wrapper=fabric_key_wrapper,
                                           allow_key_initialization=fabric_allow_key_initialization)
        direct_eventhouse = isinstance(self.engine, EventhouseEngine)
        self.require_delegated = bool(fabric_require_delegated_identity or (direct_eventhouse and self.obo))
        if self.require_delegated and (not direct_eventhouse or self.obo is None):
            raise ValueError("delegated backend identity requires a direct Eventhouse engine and on_behalf_of=")
        self.vectorizer = QueryVectorizer(self.http, self.cred, override=vectorizer,
                                          allowed_destinations=fabric_allowed_vectorizer_destinations)
        self.vectorizer.override_image = image_vectorizer
        self.reranker = SemanticReranker(self.http, self.cred, override=reranker)
        self.llm_override = fabric_llm
        if fabric_permission_enforcement not in ("strict", "tokenOptional"):
            raise ValueError("fabric_permission_enforcement must be 'strict' or 'tokenOptional'")
        self.allow_elevated = fabric_allow_elevated_read
        self.rbac_resolver = fabric_rbac_scope_resolver
        self.static_labels = list(fabric_sensitivity_labels) if fabric_sensitivity_labels is not None else None
        from ._security.permissions import IdentityResolver
        self.identity = IdentityResolver(self.http, on_behalf_of, ttl=0, override=fabric_identity_resolver)

    def read_policy(self, kwargs, *, defer_delegated=False):
        qsa = kwargs.pop("query_source_authorization", None)
        alias = kwargs.pop("x_ms_query_source_authorization", None)
        if qsa is not None and alias is not None and qsa != alias:
            raise ValueError("conflicting query source authorization values")
        qsa = qsa if qsa is not None else alias
        if qsa is not None:
            if not isinstance(qsa, str):
                raise ClientAuthenticationError("invalid query source authorization", status_code=403)
            qsa = qsa.strip()
            if qsa.lower().startswith("bearer "):
                qsa = qsa[7:].strip()
            if not qsa or any(c.isspace() for c in qsa) or qsa.lower() == "bearer":
                raise ClientAuthenticationError("invalid query source authorization", status_code=403)
        elevated = kwargs.pop("x_ms_enable_elevated_read", False)
        elevated = bool(kwargs.pop("fabric_elevated_read", False) or elevated)
        if self.require_delegated:
            if not qsa or elevated:
                raise ClientAuthenticationError("delegated Eventhouse reads need a user assertion and cannot be elevated",
                                                status_code=403)
        policy = _ReadPolicy(qsa=qsa, elevated=elevated,
                             protected=bool(qsa or elevated or self.require_delegated))
        return policy if defer_delegated else self.bind_delegated(policy)

    def bind_delegated(self, policy):
        if not self.require_delegated or policy.cred is not None:
            return policy
        try:
            cred = self.obo.credential_for(policy.qsa)
        except Exception as e:
            raise ClientAuthenticationError("delegated Eventhouse credential is unavailable", status_code=403) from e
        if not callable(getattr(cred, "token", None)):
            raise ClientAuthenticationError("delegated Eventhouse credential is unavailable", status_code=403)
        return replace(policy, cred=cred)

    def resolve_policy(self, index, policy):
        self.check_index_policy(index, policy)
        policy = self.bind_delegated(policy)
        return replace(policy, security=self.security(index, policy.qsa, policy.elevated, policy.cred),
                       protected=self.protects(index, policy))

    def check_index_policy(self, index, policy):
        if self.require_delegated and index.encryption_key:
            raise ValueError("delegated Eventhouse reads do not support client-side encrypted indexes")
        if (isinstance(self.engine, EventhouseEngine) and policy.qsa and not self.require_delegated
                and self.identity.override is None):
            raise ClientAuthenticationError("Eventhouse user assertions need on_behalf_of= or an explicit "
                                            "document-identity resolver", status_code=403)
        pf = index.permission_fields()
        if (pf or index.fabric_sensitivity_label_field) and policy.elevated and not self.allow_elevated:
            raise ClientAuthenticationError("elevated read is not allowed for this client "
                                            "(create it with fabric_allow_elevated_read=True)", status_code=403)
        if pf.get("rbacScope") and policy.qsa and not policy.elevated and self.rbac_resolver is None:
            raise ValueError("rbacScope permission fields need fabric_rbac_scope_resolver= on the client")

    @staticmethod
    def protects(index, policy):
        return bool(policy.protected or index.permission_fields() or index.fabric_sensitivity_label_field
                    or index.encryption_key or not index.key_field.retrievable)

    def llm(self, plan: Optional[Plan] = None):
        from ._query.chat import ChatModel
        params = None
        if plan is not None and plan.semantic is not None and plan.semantic.fabric_reranker is not None \
                and plan.semantic.fabric_reranker.kind == "azureOpenAIChat":
            params = plan.semantic.fabric_reranker
        m = ChatModel.from_params(self.http, self.cred, params, override=self.llm_override)
        return m if m is not None and m.available else None

    def rewrite_model(self, plan):
        llm = self.llm(plan)
        if llm is None:
            raise ValueError("query_rewrites needs a chat model: an azureOpenAIChat fabric_reranker on the semantic "
                             "configuration, or fabric_llm= on the client")
        return llm

    def synonym_maps(self, index, cred):
        f = getattr(self.engine, "synonym_maps", None)
        if f is None or not any(x.synonym_map_names for x in _all_fields(index.fields)):
            return {}
        return f(index, cred)

    # ------------------------------------------------------------------ tier 4
    def security(self, index, qsa: Optional[str], elevated: bool, cred=None):
        from ._query.odata import conj
        from ._security.permissions import label_node, permission_node
        pf = index.permission_fields()
        lf = getattr(index, "fabric_sensitivity_label_field", None)
        if not pf and not lf:
            return None
        if elevated:
            if not self.allow_elevated:
                raise ClientAuthenticationError("elevated read is not allowed for this client "
                                                "(create it with fabric_allow_elevated_read=True)", status_code=403)
            return None
        principals = None
        if qsa:
            oid, groups = self.identity.resolve(qsa)
            principals = (oid,) + tuple(groups)
        rbac = None
        if pf.get("rbacScope"):
            if qsa and self.rbac_resolver is None:
                raise ValueError("rbacScope permission fields need fabric_rbac_scope_resolver= on the client")
            rbac = list(self.rbac_resolver(qsa)) if qsa else []
        nodes = [permission_node(index, principals or (), rbac)] if pf else []
        if lf:
            labels = self.static_labels if self.static_labels is not None else \
                (self.engine.labels(cred) if hasattr(self.engine, "labels") else [])
            nodes.append(label_node(index, labels, principals))
        return conj(*nodes)

    # ------------------------------------------------------------------ first call
    def check_order_support(self, order):
        if order and getattr(self.engine, "supports_ordered_window", False) is not True:
            raise InvalidOrderBy("the engine does not support ordering before paging")

    def _spell(self, plan: Plan, cred, dbg, synonyms):
        from ._query.ai import Speller
        from ._query.plan_builder import text_leg_for
        if not plan.search_text or plan.search_text == "*" or not hasattr(self.engine, "vocabulary"):
            return
        corrected, changes = Speller(self.engine.vocabulary(plan.index, cred)).correct(plan.search_text)
        dbg["speller"] = changes
        if not changes:
            return
        old = plan.search_text
        plan.search_text = corrected
        if plan.text is not None:
            plan.text = text_leg_for(plan.index, corrected, syntax=plan.query_syntax, mode=plan.text.mode,
                                     fields=plan.text.fields, k=plan.text.k, weight=plan.text.weight,
                                     synonym_maps=synonyms, field_weights=plan.text.field_weights)
        if plan.rerank_query == old:
            plan.rerank_query = corrected
        if plan.rewrite_source == old:
            plan.rewrite_source = corrected

    def _rewrite(self, plan: Plan, dbg, synonyms):
        import dataclasses
        from ._query.ai import QueryRewriter
        from ._query.plan_builder import text_leg_for
        llm = self.rewrite_model(plan)
        src = plan.rewrite_source
        rewrites = QueryRewriter(llm).rewrite(src, plan.rewrites) if src else []
        dbg["query_rewrites"] = {"text": {"input_query": src, "rewrites": rewrites}}
        for i, r in enumerate(rewrites, 1):
            if plan.text is not None:
                leg = text_leg_for(plan.index, r, syntax="simple", mode=plan.text.mode, fields=plan.text.fields,
                                   k=plan.text.k, weight=plan.text.weight, synonym_maps=synonyms,
                                   field_weights=plan.text.field_weights, name=f"kw{i}")
                if leg is not None:
                    plan.extra_text.append(leg)
            for leg in [l for l in plan.vectors if l.text and l.rewrite_of is None]:
                plan.vectors.append(dataclasses.replace(leg, name=f"v{len(plan.vectors)}", text=r, vector=None,
                                                        rewrite_of=leg.name))

    def run(self, plan: Plan, policy: _ReadPolicy, synonyms) -> RankedResult:
        self.check_order_support(plan.order_by)
        t0 = time.perf_counter()
        timings: Dict[str, Any] = {}
        cred = policy.cred
        plan.security = policy.security
        if plan.security is not None:
            plan.filter_mode = "preFilter"
        restricted_eventhouse = plan.security is not None and isinstance(self.engine, EventhouseEngine)
        if restricted_eventhouse and (plan.rewrites or plan.speller):
            prepare_search_filters(plan, synonyms, validate_only=True)
        if plan.speller:
            if policy.protected:
                raise ValueError("lexicon spelling is not supported on protected reads")
            t = time.perf_counter()
            self._spell(plan, cred, timings, synonyms)
            timings["speller_ms"] = _ms(t)
        if plan.rewrites:
            t = time.perf_counter()
            self._rewrite(plan, timings, synonyms)
            timings["rewrite_ms"] = _ms(t)
        if plan.client_order and plan.browse:
            raise InvalidOrderBy("ordered browse does not support client relevance transforms")
        plan.validate_recall()
        prepared = prepare_search_filters(plan, synonyms) if restricted_eventhouse else None
        t = time.perf_counter()
        for leg in plan.vectors:
            if leg.vector is None:
                f = plan.index.field(leg.field)
                _, _, vec, _ = plan.index.profile_for(f)
                if leg.image_url or leg.image_b64:
                    leg.vector = self.vectorizer.embed_image(vec, leg.image_url, leg.image_b64,
                                                             cache=not policy.protected)
                else:
                    leg.vector = self.vectorizer.embed(leg.text, vec, cache=not policy.protected)
                if len(leg.vector) != f.vector_search_dimensions:
                    raise ValueError(f"vectorizer returned {len(leg.vector)} dimensions, {leg.field} has "
                                     f"{f.vector_search_dimensions}")
            if leg.metric == "cosine":
                from ._query.ai import l2_normalize
                leg.vector = l2_normalize(leg.vector)
            elif not all(math.isfinite(v) for v in leg.vector):
                raise ValueError("query vector must be finite")
        timings["vectorize_ms"] = _ms(t)
        if restricted_eventhouse:
            res = self.engine.search(plan, cred, synonym_maps=synonyms, _prepared_filters=prepared)
        else:
            try:
                res = self.engine.search(plan, cred, synonym_maps=synonyms)
            except TypeError:
                res = self.engine.search(plan, cred)
        timings["retrieve_ms"] = res.debug.get("engine_ms", 0.0)
        if plan.order_by and getattr(res, "order_applied", False) is not (not plan.client_order):
            raise InvalidOrderBy("the engine could not provide the required ordered window")
        if plan.client_order and (len(res.hits) > plan.rank_pool or
                                  any(h["id"] not in res.docs for h in res.hits)):
            raise InvalidOrderBy("the engine could not provide the complete ordered-search candidate projection")
        if plan.semantic is not None:
            t = time.perf_counter()
            self._rerank(plan, res, cred, cache=not policy.protected)
            timings["rerank_ms"] = _ms(t)
        sp = plan.scoring_profile
        if sp is not None and sp.functions:
            from ._query.relevance import apply_scoring_profile, profile_function_fields
            t = time.perf_counter()
            need = list(dict.fromkeys(f.split("/")[0] for f in profile_function_fields(sp)))
            ids = [h["id"] for h in res.hits]
            vals = res.docs if plan.client_order else (self.fetch(plan, ids, need, cred, res=res) if ids else {})
            apply_scoring_profile(sp, res.hits, vals, plan.scoring_params)
            timings["scoring_profile_ms"] = _ms(t)
        if plan.client_order:
            order_hits(res.hits, plan, res.docs)
            res.hits = res.hits[:plan.window]
            for r, h in enumerate(res.hits, 1):
                h["rank"] = r
            res.order_applied = True
        if plan.answers:
            t = time.perf_counter()
            res.answers = self._answers(plan, res, cred)
            timings["answers_ms"] = _ms(t)
        if policy.protected:
            res.debug.pop("kql", None)
        timings["total_ms"] = _ms(t0)
        res.debug.update(timings)
        return res

    def fetch(self, plan, ids, select, cred, *, res=None):
        if res is not None and getattr(res, "snapshot_fetch", None) is not None:
            return res.snapshot_fetch(ids, select)
        args = (plan.index, ids, select, cred)
        return self.engine.fetch(*args, security=plan.security) if plan.security is not None else self.engine.fetch(*args)

    def _semantic_fields(self, plan: Plan) -> List[str]:
        pf = plan.semantic.prioritized_fields
        return ([pf.title_field.field_name] if pf.title_field else []) + [f.field_name for f in pf.content_fields]

    def _answers(self, plan: Plan, res: RankedResult, cred) -> list:
        from ._query.analysis import values_at
        from ._query.relevance import extract_answers
        from .models import QueryAnswerResult
        kind, count, thr = plan.answers
        head = res.hits[:5]
        missing = [h["id"] for h in head if h["id"] not in res.docs]
        if missing:
            res.docs.update(self.fetch(plan, missing, plan.select, cred, res=res))
        fields = [f.field_name for f in plan.semantic.prioritized_fields.content_fields]
        passages = []
        for h in head:
            d = res.docs.get(h["id"], {})
            text = " ".join(v for f in fields for v in values_at(d, f))
            rel = (h.get("reranker_score") / 4.0) if h.get("reranker_score") is not None else None
            passages.append((h["id"], text, rel))
        llm = self.llm(plan)
        out = extract_answers(plan.rerank_query, passages, count, thr,
                              llm=(lambda m: llm.complete(m, json_mode=True)) if llm is not None else None)
        return [QueryAnswerResult(key=a["key"], text=a["text"], highlights=a["highlights"], score=a["score"]) for a in out]

    def _rerank(self, plan: Plan, res: RankedResult, cred, *, cache):
        from copy import deepcopy
        from ._query.analysis import values_at
        pf = plan.semantic.prioritized_fields
        head = res.hits[:plan.rerank_window]
        missing = [h["id"] for h in head if h["id"] not in res.docs]
        if missing:
            res.docs.update(self.fetch(plan, missing, plan.select, cred, res=res))
        fields = ([pf.title_field.field_name] if pf.title_field else []) + [f.field_name for f in pf.content_fields] + \
                 [f.field_name for f in pf.keywords_fields]
        available = [h for h in head if h["id"] in res.docs]
        passages = [" ".join(v for f in fields for v in values_at(res.docs[h["id"]], f)) for h in available]
        params = plan.semantic.fabric_reranker
        if params is not None and not cache:
            params = deepcopy(params)
            todo = [params]
            while todo:
                p = todo.pop()
                p.cache_size = 0
                todo.extend(getattr(p, "stages", None) or [])
        scores, order = self.reranker.rank(plan.rerank_query, passages, params, available)
        for h, sc in zip(available, scores):
            h["reranker_score"] = float(sc)
        ordered = {available[i]["id"] for i in order}
        head = [available[i] for i in order] + [h for h in head if h["id"] not in ordered]
        if cache and self.reranker.last_trace:
            res.debug["rerank_stages"] = self.reranker.last_trace
        res.hits = head + res.hits[plan.rerank_window:]
        for r, h in enumerate(res.hits, 1):
            h["rank"] = r


def _encode_token(d: dict) -> str:
    return base64.urlsafe_b64encode(zlib.compress(json.dumps(d, separators=(",", ":")).encode(), 6)).decode()


def _decode_token(t: str) -> dict:
    return json.loads(zlib.decompress(base64.urlsafe_b64decode(t.encode())).decode())


class SearchItemPaged:
    """Lazy, like the Azure SDK: nothing runs until you iterate, call by_page() or get_count().

    Paging is fast: the first call returns the whole ranked window (ids + scores) and the
    documents for the first page in one round trip; every later page is a small lookup of
    the next ids. Protected reads use this same iterator, without a resume token."""

    def __init__(self, rt: _Runtime, plan: Optional[Plan], policy: _ReadPolicy, synonyms=None, direct_page=None):
        self._rt, self._plan, self._policy = rt, plan, policy
        self._synonyms = synonyms
        self._ensure_lock = threading.Lock()
        if plan is not None:
            plan.security = policy.security
        self._direct_page = direct_page
        self._res: Optional[RankedResult] = None
        self._count: Optional[int] = None
        self._debug: Dict[str, Any] = {}

    # ------------------------------------------------------------------ internals
    def _ensure(self):
        with self._ensure_lock:
            self._ensure_once()

    def _ensure_once(self):
        if self._res is None:
            self._res = self._rt.run(self._plan, self._policy, self._synonyms)
            self._count = self._res.count
            self._debug = self._res.debug

    def _item(self, h: dict) -> dict:
        p = self._plan
        doc = self._res.docs.get(h["id"], {})
        out = _project(doc, p._output_select)
        out["@search.score"] = h["score"]
        out["@search.reranker_score"] = h.get("reranker_score")
        out["@search.highlights"] = self._highlights(doc) if p.highlight else None
        out["@search.captions"] = self._captions(doc) if p.captions else None
        return out

    def _highlights(self, doc: dict):
        from ._query.relevance import highlights_for
        p = self._plan
        terms, prefixes = set(), []
        for t in ([p.text] if p.text is not None else []) + list(p.extra_text):
            terms |= set(t.query.scoring) | t.query.highlight_terms
            prefixes += t.query.prefixes
        if not terms and not prefixes:
            return None
        spec, pre, post = p.highlight
        hl = highlights_for(doc, p.index, [n for n, _ in spec], terms, prefixes, pre, post)
        if hl:
            limits = dict(spec)
            hl = {k: v[:limits.get(k, 5)] for k, v in hl.items()}
        return hl

    def _captions(self, doc: dict):
        from ._query.relevance import best_caption
        from .models import QueryCaptionResult
        p = self._plan
        c = best_caption(doc, self._rt._semantic_fields(p), p.rerank_query or "", p.captions[1])
        return [QueryCaptionResult(text=c["text"], highlights=c["highlights"])] if c else None

    def _page(self, offset: int, n: int) -> List[dict]:
        hits = self._res.hits[offset:offset + n]
        missing = [h["id"] for h in hits if h["id"] not in self._res.docs]
        if missing:
            t = time.perf_counter()
            got = self._rt.fetch(self._plan, missing, self._plan.select, self._policy.cred, res=self._res)
            self._res.docs.update(got)
            self._debug.setdefault("page_fetch_ms", []).append(_ms(t))
        if self._policy.protected:
            hits = [h for h in hits if h["id"] in self._res.docs]
        return [self._item(h) for h in hits]

    # ------------------------------------------------------------------ public API (Azure SDK names)
    def by_page(self, continuation_token: Optional[str] = None) -> Iterator[Iterator[dict]]:
        p = self._plan
        if continuation_token:
            if self._policy.protected:
                raise ValueError("protected direct reads do not support continuation tokens; use the same iterator")
            paging_key, index_name = self._direct_page
            signature, _, payload = continuation_token.partition(".")
            expected = hmac.new(paging_key, index_name.encode() + b"\0" + payload.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature, expected):
                raise ValueError("search continuation does not match this client")
            tok = _decode_token(payload)
            self._res = RankedResult([{"id": i, "score": sc, "rank": r + 1, **({"reranker_score": rr} if rr is not None else {})}
                                      for r, (i, sc, rr) in enumerate(tok["h"])], {}, tok.get("c"))
            self._count = tok.get("c")
            offset, end = tok["o"], tok["e"]
        else:
            self._ensure()
            offset, end = p.skip, min(p.skip + p.top, len(self._res.hits))
        while offset < end:
            n = min(p.page_size, end - offset)
            page = self._page(offset, n)
            offset += n
            self._continuation = None
            if offset < end and not self._policy.protected:
                paging_key, index_name = self._direct_page
                payload = _encode_token({"o": offset, "e": end, "c": self._count,
                                         "h": [[h["id"], h["score"], h.get("reranker_score")]
                                               for h in self._res.hits]})
                signature = hmac.new(paging_key, index_name.encode() + b"\0" + payload.encode(), hashlib.sha256)
                self._continuation = signature.hexdigest() + "." + payload
            yield iter(page)

    @property
    def continuation_token(self) -> Optional[str]:
        return getattr(self, "_continuation", None)

    def __iter__(self) -> Iterator[dict]:
        for page in self.by_page():
            yield from page

    def get_count(self) -> Optional[int]:
        self._ensure()
        return self._count

    def get_facets(self) -> Optional[Dict[str, List[Dict[str, Any]]]]:
        self._ensure()
        return self._res.facets

    def get_answers(self):
        self._ensure()
        return self._res.answers

    def get_coverage(self):
        return 100.0

    def get_debug_info(self) -> Dict[str, Any]:
        """Fabric extension: stage timings in ms, index versions, and the KQL when debug=True."""
        self._ensure()
        return dict(self._debug)


class SearchClient:
    """Query and update documents in one index of an Eventhouse KQL database.

        # In trusted startup code: identity.trust_kusto_hosts("<approved-host>")
        SearchClient("https://<eventhouse>.kusto.fabric.microsoft.com", "docs", ManagedIdentityCredential(),
                     database="VectorsDB")
    """

    def __init__(self, endpoint: str, index_name: str, credential, **kwargs):
        self._index_name = index_name
        self._index_def = kwargs.pop("index_definition", None)
        self._page_size = int(kwargs.pop("page_size", 50))
        self._paging_key = secrets.token_bytes(32)
        self._max_window = int(kwargs.pop("max_window", 1000))
        self._rt = _Runtime(endpoint, credential, **kwargs)
        if self._index_def is not None:
            self._check_index(self._index_def)
            if hasattr(self._rt.engine, "pin_index"):
                self._rt.engine.pin_index(self._index_def)

    # ------------------------------------------------------------------ helpers
    @property
    def index_name(self) -> str:
        return self._index_name

    def _index(self, cred=None):
        engine = self._rt.engine
        return self._check_index(self._index_def or engine.get_index(self._index_name, cred))

    def _check_index(self, index):
        if not isinstance(index, SearchIndex) or index.name != self._index_name:
            raise ValueError("index metadata does not match the configured resource")
        index.permission_fields()
        if isinstance(self._rt.engine, EventhouseEngine):
            from ._query.analysis import validate_analyzer_columns

            validate_analyzer_columns(index)
        return index

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self) -> None:
        self._rt.http.close()

    # ------------------------------------------------------------------ search
    def search(self, search_text: Optional[str] = None, **kwargs) -> SearchItemPaged:
        defer_delegated = self._index_def is not None
        policy = self._rt.read_policy(kwargs, defer_delegated=defer_delegated)
        idx = self._index(policy.cred)
        self._rt.check_order_support(parse_order_by(idx, kwargs.get("order_by"), allow_score=True))
        trusted_reranker = self._rt.reranker.override is not None
        self._rt.check_index_policy(idx, policy)
        # Validate the whole request against the schema before resolving identity or synonyms.
        plan = build_plan(idx, search_text, page_size=self._page_size, max_window=self._max_window,
                          _trusted_reranker_override=trusted_reranker, **kwargs)
        if plan.semantic is not None:
            self._rt.reranker.check_config(plan.semantic.fabric_reranker)
        if plan.speller and self._rt.protects(idx, policy):
            raise ValueError("lexicon spelling is not supported on protected reads")
        policy = self._rt.resolve_policy(idx, policy)
        synonyms = self._rt.synonym_maps(idx, policy.cred)
        if any(x.synonym_map_names for x in _all_fields(idx.fields)):
            plan = build_plan(idx, search_text, page_size=self._page_size, max_window=self._max_window,
                              _trusted_reranker_override=trusted_reranker, synonym_maps=synonyms, **kwargs)
        return SearchItemPaged(self._rt, plan, policy, synonyms=synonyms,
                               direct_page=(self._paging_key, self._index_name))

    # ------------------------------------------------------------------ suggest / autocomplete (tier 2)
    def _prefix_query(self, idx, search_text: str, fields: List[str], fuzzy: bool):
        from ._query.lucene import Bool, Term, TextQuery, text_fields
        if not search_text or not search_text.strip() or not 1 <= len(search_text) <= 100:
            raise ValueError("search_text must be 1..100 characters")
        words = [w for w in search_text.lower().split() if w]
        tree = Bool(must=[Term(w) for w in words[:-1]] +
                    [Term(words[-1], kind="fuzzy" if fuzzy else "prefix", fuzz=1 if fuzzy else 0)])
        all_tf = text_fields(idx, idx.searchable_fields())
        tf = [t for t in all_tf if t.path in fields]
        tq = TextQuery(tree, tf, all_tf)
        if fuzzy:   # fuzzy prefix: the first len(prefix) letters within edit distance 1
            from ._query.lucene import _fuzzy_rx, _s, damerau
            p = words[-1]
            tq._kql_field_orig = tq._kql_field

            def kf(n, f, _o=tq._kql_field_orig):
                if isinstance(n, Term) and n.kind == "fuzzy":
                    cls = "[^ ]" if f.hidden else "\\w"
                    rx = "(?i)(?:^|[^\\w])" + _fuzzy_rx(n.text, cls)   # no backslash in {...} before Python 3.12
                    return f"{f.has_col} matches regex {_s(rx)}"
                return _o(n, f)
            tq._kql_field = kf
            orig_py = tq._py_field

            def pf(n, f, ft, _o=orig_py):
                if isinstance(n, Term) and n.kind == "fuzzy":
                    return any(damerau(t[:len(p)], p, 1) <= 1 or damerau(t[:len(p) + 1], p, 1) <= 1 for t in ft)
                return _o(n, f, ft)
            tq._py_field = pf
        return tq, words

    def _suggester_fields(self, idx, name, requested):
        sources = idx.suggester(name).source_fields
        searchable = set(idx.searchable_fields())
        allowed = [f for f in sources if f in searchable and retrievable_leaf(idx, f)]
        if requested is not None:
            if any(f not in allowed for f in requested):
                raise ValueError("search_fields must be retrievable searchable source fields of the suggester")
            return list(requested)
        return allowed

    def _candidates(self, idx, tq, node, cols: List[str], top: int, order_by, policy):
        from ._query.odata import KqlContext, conj, matches
        node = conj(node, policy.security)
        if isinstance(self._rt.engine, EventhouseEngine):
            c = KqlContext(idx).compile(node)
            return self._rt.engine.sample_rows(idx, tq, c.pipe if c else None, cols, top, order_by, policy.cred)
        return self._rt.engine.sample_rows(idx, lambda d: tq.matches(d),
                                           (lambda d: matches(node, d)) if node is not None else None,
                                           cols, top, order_by, policy.cred)

    def _suggestion_filter(self, value, index):
        from ._query.odata import text_predicates
        node = compile_filter(index, value)
        if any(text_predicates(node)):
            if isinstance(self._rt.engine, EventhouseEngine):
                raise ValueError("search.ismatch needs searchable fields")
            raise ValueError("search.ismatch is not available here")
        return node

    def suggest(self, search_text: str, suggester_name: str, *, use_fuzzy_matching: bool = False,
                highlight_post_tag: Optional[str] = None, highlight_pre_tag: Optional[str] = None,
                minimum_coverage: Optional[float] = None, order_by: Optional[List[str]] = None,
                search_fields: Optional[List[str]] = None, select: Optional[List[str]] = None, top: int = 5,
                filter: Optional[str] = None, **kwargs) -> List[Dict[str, Any]]:   # noqa: A002
        """Documents whose suggester fields contain words starting with the typed text.
        Returns [{"@search.text": ..., <selected fields>}] like azure.search.documents."""
        policy = self._rt.read_policy(kwargs)
        from ._query.analysis import build_analyzer
        from ._query.relevance import highlight_text
        from ._query.analysis import values_at
        idx = self._index(policy.cred)
        self._rt.check_index_policy(idx, policy)
        fields = self._suggester_fields(idx, suggester_name, search_fields)
        order = parse_order_by(idx, order_by)
        sel = output_paths(idx, list(select) if select is not None else
                           ([idx.key_field.name] if idx.key_field.retrievable else []))
        if not 1 <= int(top) <= 100:
            raise ValueError("top must be 1..100")
        node = self._suggestion_filter(filter, idx)
        policy = self._rt.resolve_policy(idx, policy)
        if not fields:
            return []
        tq, words = self._prefix_query(idx, search_text, fields, use_fuzzy_matching)
        rows = self._candidates(idx, tq, node, columns(sel + fields), top, order, policy)
        an = build_analyzer(None)
        last = words[-1]
        out = []
        for r in rows:
            text = None
            for f in fields:
                for v in values_at(r, f):
                    if any(t.startswith(last) for t in an.terms(v)) or use_fuzzy_matching:
                        text = v
                        break
                if text is not None:
                    break
            if text is None:
                continue
            if highlight_pre_tag and highlight_post_tag:
                frag = highlight_text(text, an, lambda t: t.startswith(last) or t in words[:-1], highlight_pre_tag,
                                      highlight_post_tag, 1, 10_000)
                text = frag[0] if frag else text
            out.append(dict(_project(r, sel), **{"@search.text": text}))
        return out

    def autocomplete(self, search_text: str, suggester_name: str, *, mode: Optional[str] = None,
                     use_fuzzy_matching: bool = False, highlight_post_tag: Optional[str] = None,
                     highlight_pre_tag: Optional[str] = None, minimum_coverage: Optional[float] = None,
                     search_fields: Optional[List[str]] = None, filter: Optional[str] = None,   # noqa: A002
                     top: int = 5, **kwargs) -> List[Dict[str, str]]:
        """Completes the last word (oneTerm), the last word plus the next (twoTerms), or the last
        word keeping the words before it (oneTermWithContext), ranked by document frequency."""
        policy = self._rt.read_policy(kwargs)
        mode = getattr(mode, "value", mode) or "oneTerm"
        if mode not in ("oneTerm", "twoTerms", "oneTermWithContext"):
            raise ValueError("mode must be oneTerm, twoTerms or oneTermWithContext")
        from ._query.analysis import build_analyzer, values_at
        from ._query.lucene import damerau
        idx = self._index(policy.cred)
        self._rt.check_index_policy(idx, policy)
        fields = self._suggester_fields(idx, suggester_name, search_fields)
        node = self._suggestion_filter(filter, idx)
        policy = self._rt.resolve_policy(idx, policy)
        if not fields:
            return []
        tq, words = self._prefix_query(idx, search_text, fields, use_fuzzy_matching)
        rows = self._candidates(idx, tq, node, columns(fields), 200, None, policy)
        an = build_analyzer(None)
        last, ctx = words[-1], words[:-1]
        counts: Dict[str, int] = {}
        for r in rows:
            seen = set()
            for f in fields:
                for v in values_at(r, f):
                    seq = an.terms(v)
                    for i, t in enumerate(seq):
                        ok = t.startswith(last) or (use_fuzzy_matching and damerau(t[:len(last)], last, 1) <= 1)
                        if not ok:
                            continue
                        if mode == "oneTerm":
                            c = t
                        elif mode == "twoTerms":
                            c = t + (" " + seq[i + 1] if i + 1 < len(seq) else "")
                        else:
                            if ctx and seq[max(0, i - len(ctx)):i] != ctx:
                                continue
                            c = " ".join(ctx + [t])
                        if c not in seen:
                            seen.add(c)
                            counts[c] = counts.get(c, 0) + 1
        best = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:int(top)]
        prefix = " ".join(ctx) + " " if ctx and mode != "oneTermWithContext" else ""
        out = []
        for c, _ in best:
            text = c
            if highlight_pre_tag and highlight_post_tag:
                text = highlight_pre_tag + c + highlight_post_tag
            out.append({"text": text, "query_plus_text": (prefix + c).strip()})
        return out

    # ------------------------------------------------------------------ documents
    def get_document(self, key: str, selected_fields: Optional[List[str]] = None, **kwargs) -> dict:
        policy = self._rt.read_policy(kwargs)
        idx = self._index(policy.cred)
        policy = self._rt.resolve_policy(idx, policy)
        sel = output_paths(idx, list(selected_fields) if selected_fields is not None else None)
        args = (idx, [str(key)], columns(sel), policy.cred)
        docs = self._rt.engine.fetch(*args, security=policy.security) if policy.security is not None else \
            self._rt.engine.fetch(*args)
        if str(key) not in docs:
            raise ResourceNotFoundError(f"document {key!r} not found", status_code=404)
        return _project(docs[str(key)], sel)

    def get_document_count(self, **kwargs) -> int:
        policy = self._rt.read_policy(kwargs)
        idx = self._index(policy.cred)
        policy = self._rt.resolve_policy(idx, policy)
        args = (idx, policy.cred)
        if policy.security is not None:
            return self._rt.engine.document_count(*args, security=policy.security)
        return self._rt.engine.document_count(*args)

    def _write(self, actions: List[Dict[str, Any]], **kwargs) -> List[IndexingResult]:
        if self._rt.require_delegated:
            raise ValueError("writes need a separate, explicitly service-identity client")
        pairs = [(a["@search.action"], {k: v for k, v in a.items() if k != "@search.action"}) for a in actions]
        assume_new = kwargs.get("fabric_assume_new", False)
        if isinstance(self._rt.engine, EventhouseEngine):
            self._rt.engine.check_write_actions([a for a, _ in pairs], assume_new=assume_new)
        return self._rt.engine.index_actions(self._index(), pairs, None, assume_new=assume_new)

    def upload_documents(self, documents: Sequence[dict], **kwargs) -> List[IndexingResult]:
        return self._write([dict(d, **{"@search.action": "upload"}) for d in documents], **kwargs)

    def merge_documents(self, documents: Sequence[dict], **kwargs) -> List[IndexingResult]:
        return self._write([dict(d, **{"@search.action": "merge"}) for d in documents], **kwargs)

    def merge_or_upload_documents(self, documents: Sequence[dict], **kwargs) -> List[IndexingResult]:
        return self._write([dict(d, **{"@search.action": "mergeOrUpload"}) for d in documents], **kwargs)

    def delete_documents(self, documents: Sequence[dict], **kwargs) -> List[IndexingResult]:
        return self._write([dict(d, **{"@search.action": "delete"}) for d in documents], **kwargs)

    def index_documents(self, batch: "IndexDocumentsBatch", **kwargs) -> List[IndexingResult]:
        return self._write(batch.actions, **kwargs)


class IndexDocumentsBatch:
    def __init__(self):
        self._actions: List[Dict[str, Any]] = []

    def _add(self, action, docs):
        if isinstance(docs, dict):
            docs = [docs]
        new = [dict(d, **{"@search.action": action}) for d in docs]
        self._actions += new
        return new

    def add_upload_actions(self, *documents):
        return self._add("upload", documents[0] if len(documents) == 1 and isinstance(documents[0], list) else list(documents))

    def add_delete_actions(self, *documents):
        return self._add("delete", documents[0] if len(documents) == 1 and isinstance(documents[0], list) else list(documents))

    def add_merge_actions(self, *documents):
        return self._add("merge", documents[0] if len(documents) == 1 and isinstance(documents[0], list) else list(documents))

    def add_merge_or_upload_actions(self, *documents):
        return self._add("mergeOrUpload", documents[0] if len(documents) == 1 and isinstance(documents[0], list) else list(documents))

    @property
    def actions(self) -> List[Dict[str, Any]]:
        return list(self._actions)

    def dequeue_actions(self) -> List[Dict[str, Any]]:
        a, self._actions = self._actions, []
        return a

    def __len__(self):
        return len(self._actions)
