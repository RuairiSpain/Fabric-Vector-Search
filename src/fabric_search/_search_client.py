"""SearchClient and SearchItemPaged."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
import zlib
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

from ._engines.engine import EventhouseEngine, LocalEngine, _all_fields, _ms
from ._query.fields import columns, output_paths, project as _project, retrievable_leaf
from ._query.plan import Plan, RankedResult
from ._query.plan_builder import build_plan, compile_filter, parse_order_by
from ._runtime import Runtime
from ._security.permissions import ReadPolicy
from .exceptions import ResourceNotFoundError
from .indexes.models import SearchIndex, _choice
from .models import IndexingResult


def _encode_token(d: dict) -> str:
    return base64.urlsafe_b64encode(zlib.compress(json.dumps(d, separators=(",", ":")).encode(), 6)).decode()


def _decode_token(t: str) -> dict:
    return json.loads(zlib.decompress(base64.urlsafe_b64decode(t.encode())).decode())


class SearchItemPaged:
    """The results of a search. Lazy: nothing runs until you iterate, call by_page() or get_count().

    Paging is fast: the first call returns the whole ranked window (ids + scores) and the
    documents for the first page in one round trip; every later page is a small lookup of
    the next ids. Protected reads use this same iterator, without a resume token."""

    def __init__(self, rt: Runtime, plan: Optional[Plan], policy: ReadPolicy, synonyms=None, direct_page=None):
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
        c = best_caption(doc, p.semantic.field_names(keywords=False), p.rerank_query or "", p.captions[1])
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

    # ------------------------------------------------------------------ public API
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

    def get_debug_info(self) -> Dict[str, Any]:
        """Stage timings in ms, index versions, and the KQL when debug=True."""
        self._ensure()
        return dict(self._debug)


class SearchClient:
    """Searches one index of a Fabric Eventhouse, and adds or deletes its documents.

        client = SearchClient("https://<eventhouse>.kusto.fabric.microsoft.com", "docs",
                              ManagedIdentityCredential(), database="VectorsDB")
        for doc in client.search("reset my password", filter="category eq 'it'", top=5):
            print(doc["@search.score"], doc["title"])

    Name the user of a request with user_id=, user_token= or user_assertion= on any read; see
    fabric_search.identity. Keyword arguments of the client:

    database             the KQL database (required with an endpoint)
    chat_model           fn(messages) -> text, for query rewrites, answers and chat reranking
    vectorizer, image_vectorizer, reranker    your own functions in place of the configured models
    allowed_vectorizer_destinations           hosts that a Web API vectorizer may call
    on_behalf_of         OnBehalfOf, to exchange user_assertion=
    require_user_identity      refuse reads that do not name a user
    identity_resolver    fn(user) -> (object id, group ids), in place of Microsoft Graph
    allow_elevated_read  permit elevated_read=True
    sensitivity_labels, rbac_scope_resolver, key_wrapper, allow_key_initialization    see the security guide
    index_definition     a SearchIndex, to skip reading the definition from the database
    page_size, max_window, transport, retry_total, connection_timeout, application_name, audience
    """

    def __init__(self, endpoint: Optional[str], index_name: str, credential=None, *,
                 index_definition: Optional[SearchIndex] = None, page_size: int = 50, max_window: int = 1000, **kwargs):
        self._index_name = index_name
        self._index_def = index_definition
        self._page_size = int(page_size)
        self._paging_key = secrets.token_bytes(32)
        self._max_window = int(max_window)
        self._rt = Runtime(endpoint, credential, **kwargs)
        if self._index_def is not None:
            self._check_index(self._index_def)
            if hasattr(self._rt.engine, "pin_index"):
                self._rt.engine.pin_index(self._index_def)

    @classmethod
    def from_documents(cls, index: SearchIndex, documents: Sequence[dict] = (), *, synonym_maps: Sequence[Any] = (),
                       sensitivity_labels: Sequence[Any] = (), key_wrapper=None, credential=None,
                       nlist: Optional[int] = None, nprobe: int = 8, **kwargs) -> "SearchClient":
        """An index held in memory, for tests, notebooks and small data sets. Needs no Fabric connection."""
        engine = LocalEngine(index, documents, nlist=nlist, nprobe=nprobe, synonym_maps=synonym_maps,
                             labels=sensitivity_labels, key_wrapper=key_wrapper)
        return cls(None, index.name, credential, engine=engine, **kwargs)

    @classmethod
    def from_alias(cls, alias: str, *, aliases_file=None, credential=None, **kwargs) -> "SearchClient":
        """The index that an alias names: SearchClient.from_alias("SupportArticles")."""
        from ._setup import search_client_from_alias
        return search_client_from_alias(cls, alias, aliases_file=aliases_file, credential=credential, **kwargs)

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

    def _read_policy(self, kwargs) -> ReadPolicy:
        policy = self._rt.bind(self._rt.read_policy(kwargs))
        if kwargs:
            raise TypeError(f"unexpected keyword arguments {sorted(kwargs)}")
        return policy

    # ------------------------------------------------------------------ search
    def search(self, search_text: Optional[str] = None, **kwargs) -> SearchItemPaged:
        """Search with text, vectors or both. mode="hybrid" | "vector" | "keyword" uses the index's
        vectorizer for the text; vector_queries= takes VectorQuery objects instead."""
        policy = self._rt.read_policy(kwargs)
        if self._index_def is None:
            policy = self._rt.bind(policy)
        idx = self._index(policy.cred)
        self._rt.check_order_support(parse_order_by(idx, kwargs.get("order_by"), allow_score=True))
        trusted_reranker = self._rt.reranker.override is not None
        self._rt.check_index_policy(idx, policy)
        # Validate the whole request against the schema before resolving identity or synonyms.
        kwargs = {"page_size": self._page_size, **kwargs}
        plan = build_plan(idx, search_text, max_window=self._max_window,
                          _trusted_reranker_override=trusted_reranker, **kwargs)
        if plan.semantic is not None:
            self._rt.reranker.check_config(plan.semantic.reranker)
        if plan.speller and self._rt.protects(idx, policy):
            raise ValueError("lexicon spelling is not supported on protected reads")
        policy = self._rt.resolve_policy(idx, policy)
        synonyms = self._rt.synonym_maps(idx, policy.cred)
        if any(x.synonym_map_names for x in _all_fields(idx.fields)):
            plan = build_plan(idx, search_text, max_window=self._max_window,
                              _trusted_reranker_override=trusted_reranker, synonym_maps=synonyms, **kwargs)
        return SearchItemPaged(self._rt, plan, policy, synonyms=synonyms,
                               direct_page=(self._paging_key, self._index_name))

    # ------------------------------------------------------------------ suggest / autocomplete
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
                order_by: Optional[List[str]] = None,
                search_fields: Optional[List[str]] = None, select: Optional[List[str]] = None, top: int = 5,
                filter: Optional[str] = None, **kwargs) -> List[Dict[str, Any]]:   # noqa: A002
        """Documents whose suggester fields contain words starting with the typed text.
        Returns [{"@search.text": ..., <selected fields>}]."""
        policy = self._read_policy(kwargs)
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
                     highlight_pre_tag: Optional[str] = None,
                     search_fields: Optional[List[str]] = None, filter: Optional[str] = None,   # noqa: A002
                     top: int = 5, **kwargs) -> List[Dict[str, str]]:
        """Completes the last word (oneTerm), the last word plus the next (twoTerms), or the last
        word keeping the words before it (oneTermWithContext), ranked by document frequency."""
        policy = self._read_policy(kwargs)
        mode = _choice("mode", mode or "oneTerm", ("oneTerm", "twoTerms", "oneTermWithContext"))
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
        policy = self._read_policy(kwargs)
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
        policy = self._read_policy(kwargs)
        idx = self._index(policy.cred)
        policy = self._rt.resolve_policy(idx, policy)
        args = (idx, policy.cred)
        if policy.security is not None:
            return self._rt.engine.document_count(*args, security=policy.security)
        return self._rt.engine.document_count(*args)

    def _write(self, action: str, documents, new_keys_only: bool = False) -> List[IndexingResult]:
        if self._rt.require_user:
            raise ValueError("writes run as the application; use a client without require_user_identity= "
                             "and on_behalf_of=")
        if isinstance(documents, dict):
            documents = [documents]
        pairs = [(action, {k: v for k, v in d.items() if not k.startswith("@search.")}) for d in documents]
        engine = self._rt.engine
        if isinstance(engine, EventhouseEngine):
            engine.check_write_actions([a for a, _ in pairs], assume_new=new_keys_only)
        return engine.index_actions(self._index(), pairs, None, assume_new=new_keys_only)

    def upload_documents(self, documents: Union[dict, Sequence[dict]], *,
                         new_keys_only: bool = False) -> List[IndexingResult]:
        """Add documents, or replace those with the same key. An Eventhouse cannot replace a document
        atomically: there, new_keys_only=True is required and states that no key exists yet. To replace
        documents in an Eventhouse, use SearchIndexClient.build_index()."""
        return self._write("upload", documents, new_keys_only)

    def merge_documents(self, documents: Union[dict, Sequence[dict]]) -> List[IndexingResult]:
        """Change some fields of existing documents (not available on an Eventhouse)."""
        return self._write("merge", documents)

    def merge_or_upload_documents(self, documents: Union[dict, Sequence[dict]]) -> List[IndexingResult]:
        """Merge, or add when the key is new (not available on an Eventhouse)."""
        return self._write("mergeOrUpload", documents)

    def delete_documents(self, documents: Union[dict, Sequence[dict]]) -> List[IndexingResult]:
        """Delete documents by key: [{"id": "1"}, ...]."""
        return self._write("delete", documents)
