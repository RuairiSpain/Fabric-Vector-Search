"""What a SearchClient runs a request with: engine, credentials, models, and the identity of the reader."""
from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Any, Callable, Dict, Optional, Sequence

from ._engines.engine import EventhouseEngine, _all_fields, _ms
from ._engines.kql import prepare_search_filters
from ._engines.kusto import KustoConnection
from ._http import HttpPipeline
from ._query.ai import QueryVectorizer, SemanticReranker
from ._query.odata import conj
from ._query.plan import Plan, RankedResult, order_hits
from ._query.plan_builder import InvalidOrderBy
from ._security.permissions import (USER_ARGUMENTS, IdentityResolver, ReadPolicy, check_identity, check_principals,
                                    label_node, permission_node)
from .exceptions import ClientAuthenticationError
from .identity import StaticTokenCredential, wrap


class Runtime:
    """Shared by the sync and async clients."""

    def __init__(self, endpoint: Optional[str], credential, *, database: Optional[str] = None,
                 audience: Optional[str] = None, engine=None, on_behalf_of=None, require_user_identity: bool = False,
                 allow_elevated_read: bool = False, identity_resolver: Optional[Callable] = None,
                 rbac_scope_resolver: Optional[Callable] = None, sensitivity_labels: Optional[Sequence[Any]] = None,
                 vectorizer: Optional[Callable] = None, image_vectorizer: Optional[Callable] = None,
                 allowed_vectorizer_destinations=None, reranker: Optional[Callable] = None,
                 chat_model: Optional[Callable] = None, key_wrapper=None, allow_key_initialization: bool = False,
                 transport: Optional[Callable] = None, retry_total: int = 3, connection_timeout: float = 30.0,
                 application_name: str = "fabric-search"):
        self.endpoint = endpoint
        self.cred = wrap(credential)
        self.obo = on_behalf_of
        self.http = HttpPipeline(timeout=connection_timeout, retries=retry_total, transport=transport)
        if engine is not None:
            self.engine = engine
        else:
            if not database:
                raise ValueError("database= is required (the KQL database that holds the index)")
            conn = KustoConnection(endpoint, database, self.cred, self.http, audience, application_name)
            self.engine = EventhouseEngine(conn, key_wrapper=key_wrapper,
                                           allow_key_initialization=allow_key_initialization)
        self.eventhouse = isinstance(self.engine, EventhouseEngine)
        if self.obo is not None and not self.eventhouse:
            raise ValueError("on_behalf_of= needs an Eventhouse")
        self.require_user = bool(require_user_identity or self.obo is not None)
        self.vectorizer = QueryVectorizer(self.http, self.cred, override=vectorizer,
                                          allowed_destinations=allowed_vectorizer_destinations)
        self.vectorizer.override_image = image_vectorizer
        self.reranker = SemanticReranker(self.http, self.cred, override=reranker)
        self.llm_override = chat_model
        self.allow_elevated = bool(allow_elevated_read)
        self.rbac_resolver = rbac_scope_resolver
        self.static_labels = list(sensitivity_labels) if sensitivity_labels is not None else None
        self.identity = IdentityResolver(self.http, on_behalf_of, self.cred, override=identity_resolver)

    # ------------------------------------------------------------------ who is reading
    def read_policy(self, kwargs) -> ReadPolicy:
        """Take the identity arguments out of kwargs. Raises instead of reading as the application when an
        argument was given without a value, for example user_token=headers.get("x-missing")."""
        given = {}
        for name in USER_ARGUMENTS:
            if name in kwargs:
                given[name] = kwargs.pop(name)
        groups = kwargs.pop("group_ids", None)
        elevated = kwargs.pop("elevated_read", False) is True
        if len(given) > 1:
            raise ValueError("give only one of user_token, user_assertion and user_id")
        kind, value = next(iter(given.items()), (None, None))
        if kind is not None:
            value = check_identity(kind, value)
        if groups is not None and kind != "user_id":
            raise ValueError("group_ids= goes with user_id=")
        if elevated and kind is not None:
            raise ValueError("elevated_read reads as the application; it cannot be combined with a user")
        if self.require_user and kind is None:
            raise ClientAuthenticationError("this client only reads for a user: give user_token=, user_assertion= or "
                                            "user_id=", status_code=403)
        if self.obo is not None and kind == "user_id":
            raise ClientAuthenticationError("a client with on_behalf_of= reads with the user's own token",
                                            status_code=403)
        if kind == "user_assertion" and self.obo is None and (self.eventhouse or self.identity.override is None):
            raise ClientAuthenticationError("user_assertion= needs on_behalf_of= on the client", status_code=403)
        return ReadPolicy(kind=kind, user=value, groups=None if groups is None else tuple(check_principals(groups)),
                          elevated=elevated, protected=bool(kind or elevated or self.require_user))

    def bind(self, policy: ReadPolicy) -> ReadPolicy:
        """The credential that sends the queries of this read: the user's own for user_token and
        user_assertion, else None (the client's credential)."""
        if policy.kind not in ("user_token", "user_assertion") or policy.cred is not None or not self.eventhouse:
            return policy
        if policy.kind == "user_token":
            return replace(policy, cred=wrap(StaticTokenCredential(policy.user)))
        try:
            cred = self.obo.credential_for(policy.user)
        except Exception as e:
            raise ClientAuthenticationError("the user's Eventhouse credential is unavailable", status_code=403) from e
        if not callable(getattr(cred, "token", None)):
            raise ClientAuthenticationError("the user's Eventhouse credential is unavailable", status_code=403)
        return replace(policy, cred=cred)

    def check_index_policy(self, index, policy):
        if policy.kind in ("user_token", "user_assertion") and self.eventhouse and index.encryption_key:
            raise ValueError("queries that run as the user do not support client-side encrypted indexes")
        pf = index.permission_fields()
        if (pf or index.sensitivity_label_field) and policy.elevated and not self.allow_elevated:
            raise ClientAuthenticationError("elevated read is not allowed for this client "
                                            "(create it with allow_elevated_read=True)", status_code=403)
        if pf.get("rbacScope") and policy.kind and self.rbac_resolver is None:
            raise ValueError("rbacScope permission fields need rbac_scope_resolver= on the client")

    def resolve_policy(self, index, policy):
        self.check_index_policy(index, policy)
        policy = self.bind(policy)
        return replace(policy, security=self.security(index, policy), protected=self.protects(index, policy))

    @staticmethod
    def protects(index, policy):
        return bool(policy.protected or index.permission_fields() or index.sensitivity_label_field
                    or index.encryption_key or not index.key_field.retrievable)

    def security(self, index, policy):
        """The filter that keeps documents the reader may not see out of every part of the query."""
        pf, lf = index.permission_fields(), index.sensitivity_label_field
        if (not pf and not lf) or policy.elevated:
            return None
        labels = []
        if lf:
            labels = self.static_labels if self.static_labels is not None else \
                (self.engine.labels(policy.cred) if hasattr(self.engine, "labels") else [])
        principals = ()
        if policy.kind:
            need_groups = bool(pf.get("groupIds") or lf)
            principals = self.identity.principals(policy, need_groups, self.engine, index, labels)
        rbac = list(self.rbac_resolver(policy.user)) if pf.get("rbacScope") and policy.kind else []
        nodes = [permission_node(index, principals, rbac)] if pf else []
        if lf:
            nodes.append(label_node(index, labels, principals))
        return conj(*nodes)

    def llm(self, plan: Optional[Plan] = None):
        from ._query.chat import ChatModel
        params = None
        if plan is not None and plan.semantic is not None and plan.semantic.reranker is not None \
                and plan.semantic.reranker.kind == "azureOpenAIChat":
            params = plan.semantic.reranker
        m = ChatModel.from_params(self.http, self.cred, params, override=self.llm_override)
        return m if m is not None and m.available else None

    def rewrite_model(self, plan):
        llm = self.llm(plan)
        if llm is None:
            raise ValueError("query_rewrites needs a chat model: an azureOpenAIChat reranker on the semantic "
                             "configuration, or chat_model= on the client")
        return llm

    def synonym_maps(self, index, cred):
        f = getattr(self.engine, "synonym_maps", None)
        if f is None or not any(x.synonym_map_names for x in _all_fields(index.fields)):
            return {}
        return f(index, cred)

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

    def run(self, plan: Plan, policy: ReadPolicy, synonyms) -> RankedResult:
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
                vec = plan.index.vector_profile(f).vectorizer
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
        extra = {"_prepared_filters": prepared} if restricted_eventhouse else {}
        res = self.engine.search(plan, cred, synonym_maps=synonyms, **extra)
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
        if plan.group_by:
            self._group(plan, res, cred)
        if plan.answers:
            t = time.perf_counter()
            res.answers = self._answers(plan, res, cred)
            timings["answers_ms"] = _ms(t)
        if policy.protected:
            res.debug.pop("kql", None)
        timings["total_ms"] = _ms(t0)
        res.debug.update(timings)
        return res

    def _group(self, plan, res, cred):
        """Keep the best result per value of group_by. Results without a value stay on their own."""
        want, seen, kept = plan.skip + plan.top, set(), []
        for start in range(0, len(res.hits), 200):
            part = res.hits[start:start + 200]
            missing = [h["id"] for h in part if h["id"] not in res.docs]
            values = self.fetch(plan, missing, [plan.group_by], cred, res=res) if missing else {}
            for h in part:
                doc = res.docs.get(h["id"]) or values.get(h["id"])
                if doc is None:
                    continue
                value = doc.get(plan.group_by)
                if value is not None and value in seen:
                    continue
                seen.add(value)
                kept.append(h)
            if len(kept) >= want:
                break
        res.hits = kept[:want]
        for r, h in enumerate(res.hits, 1):
            h["rank"] = r

    def fetch(self, plan, ids, select, cred, *, res=None):
        if res is not None and getattr(res, "snapshot_fetch", None) is not None:
            return res.snapshot_fetch(ids, select)
        args = (plan.index, ids, select, cred)
        return self.engine.fetch(*args, security=plan.security) if plan.security is not None else self.engine.fetch(*args)

    def _answers(self, plan: Plan, res: RankedResult, cred) -> list:
        from ._query.analysis import values_at
        from ._query.relevance import extract_answers
        from .models import QueryAnswerResult
        kind, count, thr = plan.answers
        head = res.hits[:5]
        missing = [h["id"] for h in head if h["id"] not in res.docs]
        if missing:
            res.docs.update(self.fetch(plan, missing, plan.select, cred, res=res))
        fields = list(plan.semantic.content_fields)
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
        head = res.hits[:plan.rerank_window]
        missing = [h["id"] for h in head if h["id"] not in res.docs]
        if missing:
            res.docs.update(self.fetch(plan, missing, plan.select, cred, res=res))
        fields = plan.semantic.field_names()
        available = [h for h in head if h["id"] in res.docs]
        passages = [" ".join(v for f in fields for v in values_at(res.docs[h["id"]], f)) for h in available]
        params = plan.semantic.reranker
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
