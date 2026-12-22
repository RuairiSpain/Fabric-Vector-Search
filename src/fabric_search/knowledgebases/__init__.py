"""KnowledgeBaseClient: finds the passages for a question, or a whole conversation, in several sources.

    client = KnowledgeBaseClient(endpoint, "support", credential, database="VectorsDB")
    result = client.retrieve("How long is the refund period?")
    result.text          # the passages as JSON, or an answer that cites them as [ref_id:N]
    result.references    # where each passage came from"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .._http import HttpPipeline
from .._security.permissions import USER_ARGUMENTS, check_identity
from ..exceptions import ClientAuthenticationError
from ..identity import wrap
from ..indexes._index_client import _conn, _Registry
from ..indexes.models import _choice
from ..models import VectorQuery
from . import models as _models
from ._sources import sharepoint_search, web_search
from .models import *  # noqa: F401,F403
from .models import OUTPUT_MODES, REASONING_EFFORTS, RetrievalReference, RetrievalResult

_PLAN = """You plan searches for a retrieval system.
{instructions}
Knowledge sources:
{sources}

Conversation (most recent last):
{conversation}

Write up to {n} short, self-contained search queries that together cover what the user needs now
(resolve pronouns and references from the conversation). Return JSON only:
{{"queries": ["..."]}}"""

_FOLLOW = """The user asked: {question}
Searches so far returned these passages (ref_id: title - snippet):
{found}

If important parts of the question are not covered, write up to {n} new search queries for the gaps;
otherwise return an empty list. JSON only: {{"queries": ["..."]}}"""

_ANSWER = """Answer the user's question using only the sources below. Cite every statement with
[ref_id:N] using the ref_id of the source. If the sources do not contain the answer, say so.
{instructions}

Sources (JSON):
{sources}

Conversation:
{conversation}"""


_USER_ARGUMENTS = (*USER_ARGUMENTS, "group_ids", "elevated_read")
Messages = Union[str, Sequence[Dict[str, str]]]


class KnowledgeBaseClient:
    """chat_model        fn(messages, json_mode, stream) -> text, in place of the Azure OpenAI deployment
    web_search         fn(query, top) -> [{"url", "title", "content"}], for "web" sources
    search_client_factory    fn(index name) -> SearchClient, for example an in-memory index
    Other keyword arguments go to the SearchClient of each index (on_behalf_of, identity_resolver, ...)."""

    def __init__(self, endpoint: Optional[str], knowledge_base_name: str, credential=None, *,
                 database: Optional[str] = None, max_workers: int = 8, chat_model: Optional[Callable] = None,
                 web_search: Optional[Callable] = None, search_client_factory: Optional[Callable] = None,
                 _connection=None, **kwargs):
        self._endpoint, self._cred = endpoint, credential
        self.knowledge_base_name = knowledge_base_name
        self._factory = search_client_factory
        self._kw = dict(kwargs, database=database, chat_model=chat_model)
        self._reg = _Registry(_conn(endpoint, credential, database, kwargs.get("audience"), kwargs.get("transport"),
                                    kwargs.get("retry_total", 3), kwargs.get("connection_timeout", 30.0), _connection))
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._clients: Dict[str, Any] = {}
        self._obo = kwargs.get("on_behalf_of")
        self._chat_model, self._web = chat_model, web_search
        self._http = getattr(self._reg.conn, "http", None) or HttpPipeline(transport=kwargs.get("transport"))
        self._wcred = wrap(credential)

    # ------------------------------------------------------------------ helpers
    def _client(self, index_name: str):
        if index_name not in self._clients:
            if self._factory:
                self._clients[index_name] = self._factory(index_name)
            else:
                from .._search_client import SearchClient
                self._clients[index_name] = SearchClient(self._endpoint, index_name, self._cred, **self._kw)
        return self._clients[index_name]

    def _llm(self, kb):
        from .._query.chat import ChatModel
        m = ChatModel.from_params(self._http, self._wcred, kb.chat_model, override=self._chat_model)
        if m is None or not m.available:
            raise ValueError("this needs a chat model: set chat_model=AzureOpenAIChatModel(...) on the knowledge base")
        return m

    @staticmethod
    def _conversation(question) -> Tuple[str, str]:
        """(the conversation, the last user message)"""
        if isinstance(question, str):
            return f"user: {question}", question
        messages = list(question or ())
        if any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
               or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError('messages are dicts such as {"role": "user", "content": "..."}')
        users = [m["content"] for m in messages if m["role"] == "user"]
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages), users[-1] if users else ""

    def _queries(self, kb, prompt: str, n: int, activity, **extra) -> List[str]:
        t = time.perf_counter()
        out = self._llm(kb).complete_json([{"role": "user", "content": prompt}]).get("queries")
        qs = [str(x).strip() for x in (out if isinstance(out, list) else []) if str(x).strip()][:n]
        activity.append({"id": len(activity), "type": "planning", "elapsed_ms": _ms(t), "queries": qs, **extra})
        return qs

    # ------------------------------------------------------------------ one search per (source, query)
    def _search(self, ks, query: str, filters, user) -> Tuple[List[dict], float]:
        t = time.perf_counter()
        if ks.kind == "sharePoint":
            assertion = user.get("user_assertion")
            cred = self._obo.credential_for(assertion) if self._obo is not None and assertion else None
            items = sharepoint_search(self._http, cred, query, ks)
        elif ks.kind == "web":
            items = web_search(self._web, query, ks)
        else:
            items = self._search_index(ks, query, filters.get(ks.name), user)
        return items, _ms(t)

    def _search_index(self, ks, query, filter_, user):
        client = self._client(ks.index_name)
        idx = client._index(client._rt.bind(client._rt.read_policy(dict(user))).cred)
        kw: Dict[str, Any] = {"top": 10, "select": ks.source_fields or None, "filter": filter_, **user}
        vector = [f for f in idx.vector_fields()
                  if idx.vector_profile(f).vectorizer is not None or client._rt.vectorizer.override]
        if vector:
            kw["vector_queries"] = [VectorQuery(text=query, k_nearest_neighbors=50, fields=vector[0].name)]
        sem = idx.semantic_configuration(ks.semantic_configuration_name)
        if sem is not None and (sem.reranker is not None or client._rt.reranker.override):
            kw.update(query_type="semantic", semantic_configuration_name=sem.name)
        items = list(client.search(query if idx.searchable_fields() else None, **kw))
        for it in items:
            it["__key"] = it.get(idx.key_field.name)
        return items

    def _round(self, sources, queries, filters, threshold, user, activity, merged, seen):
        jobs = [(ks, q) for ks in sources for q in queries]
        for (ks, query), (items, ms) in zip(jobs, self._pool.map(lambda j: self._search(*j, filters, user), jobs)):
            activity.append({"id": len(activity), "type": "search", "source_name": ks.name, "kind": ks.kind,
                             "query": query, "count": len(items), "elapsed_ms": ms})
            for rank, it in enumerate(items):
                reranked = it.get("@search.reranker_score")
                if threshold is not None and reranked is not None and reranked < threshold:
                    continue
                ident = (ks.name, it.get("__key") or it.get("url") or it.get("id"))
                if ident in seen:
                    continue
                seen.add(ident)
                score = it.get("@search.score")
                merged.append((-1.0 if reranked is None else reranked,
                               1.0 / (61 + rank) if score is None else float(score), it, ks))

    def _retrieve(self, question, queries, filters, reranker_threshold, max_output_size, reasoning_effort, output_mode,
                  user):
        unknown = set(user) - set(_USER_ARGUMENTS)
        if unknown:
            raise TypeError(f"unexpected keyword arguments {sorted(unknown)}")
        named = [(k, user[k]) for k in USER_ARGUMENTS if k in user]     # before the question reaches any model
        for kind, value in named:
            check_identity(kind, value)
        if self._kw.get("require_user_identity") and not named:
            raise ClientAuthenticationError("this client only reads for a user: give user_token=, user_assertion= or "
                                            "user_id=", status_code=403)
        kb = self._reg.one("knowledgeBase", self.knowledge_base_name)
        effort = _choice("reasoning_effort", reasoning_effort or kb.reasoning_effort, REASONING_EFFORTS)
        mode = _choice("output_mode", output_mode or kb.output_mode, OUTPUT_MODES)
        sources = [self._reg.one("knowledgeSource", name) for name in kb.knowledge_sources]
        filters = dict(filters or {})
        stray = set(filters) - {ks.name for ks in sources if ks.kind == "searchIndex"}
        if stray:
            raise ValueError(f"filters= names no index source of this knowledge base: {sorted(stray)}")
        activity: List[Dict[str, Any]] = []
        conversation, last = self._conversation(question)
        if queries:
            queries = [str(x) for x in queries]
        elif not last:
            raise ValueError("give a question, messages with a user message, or queries=")
        elif effort == "minimal":
            queries = [last]
        else:
            n = 3 if effort == "low" else 5
            listing = "\n".join(f"- {ks.name} ({ks.kind}): {ks.description or ''}" for ks in sources)
            queries = self._queries(kb, _PLAN.format(instructions=kb.retrieval_instructions or "", sources=listing,
                                                     conversation=conversation, n=n), n, activity) or [last]
        merged: List[tuple] = []
        seen: set = set()
        self._round(sources, queries, filters, reranker_threshold, user, activity, merged, seen)
        order = lambda m: (-m[0], -m[1])  # noqa: E731
        if effort == "medium":
            found = "\n".join(f"{i}: {m[2].get('title') or ''} - {_snippet(m[2])}"
                              for i, m in enumerate(sorted(merged, key=order)[:15]))
            more = self._queries(kb, _FOLLOW.format(question=last or " ".join(queries), found=found or "(nothing)", n=3),
                                 3, activity, round=2)
            more = [x for x in more if x not in queries]
            if more:
                self._round(sources, more, filters, reranker_threshold, user, activity, merged, seen)
        content, refs, used = [], [], 0
        for reranked, score, it, ks in sorted(merged, key=order):
            data = {k: v for k, v in it.items() if not k.startswith("@search.") and not k.startswith("__")}
            size = len(json.dumps(data, ensure_ascii=False, default=str))
            if used + size > max_output_size and content:
                break
            used += size
            ref_id = len(content)
            content.append({"ref_id": ref_id, **data})
            key = it.get("__key")
            refs.append(RetrievalReference(id=str(ref_id), source_name=ks.name, kind=ks.kind,
                                           key=None if key is None else str(key), url=data.get("url"),
                                           title=data.get("title"), score=score,
                                           reranker_score=None if reranked < 0 else reranked, source_data=data))
        return kb, mode, content, refs, activity, conversation if last else "user: " + " ".join(queries)

    @staticmethod
    def _answer_messages(kb, conversation, content):
        return [{"role": "user", "content": _ANSWER.format(
            instructions=kb.answer_instructions or "", sources=json.dumps(content, ensure_ascii=False, default=str),
            conversation=conversation)}]

    # ------------------------------------------------------------------ public API
    def retrieve(self, question: Optional[Messages] = None, *, queries: Sequence[str] = (),
                 filters: Optional[Dict[str, str]] = None, reranker_threshold: Optional[float] = None,
                 max_output_size: int = 20_000, reasoning_effort: Optional[str] = None,
                 output_mode: Optional[str] = None, **user) -> RetrievalResult:
        """question            the question, or messages [{"role": "user", "content": "..."}]
        queries             search for these texts as they are, without planning
        filters             an OData filter per index source: {"policies": "country eq 'IE'"}
        reranker_threshold  leave out passages that the reranker scores lower (0-4)
        max_output_size     characters of passages, about 4 per token
        reasoning_effort, output_mode    in place of the values of the knowledge base
        user_id=, user_token=, user_assertion=, group_ids=    who reads, as for SearchClient.search()"""
        kb, mode, content, refs, activity, conversation = self._retrieve(
            question, queries, filters, reranker_threshold, max_output_size, reasoning_effort, output_mode, user)
        if mode == "answerSynthesis":
            t = time.perf_counter()
            text = self._llm(kb).complete(self._answer_messages(kb, conversation, content))
            activity.append({"id": len(activity), "type": "answer", "elapsed_ms": _ms(t)})
        else:
            text = json.dumps(content, ensure_ascii=False, default=str)
        return RetrievalResult(text=text, references=refs, activity=activity)

    def retrieve_stream(self, question: Optional[Messages] = None, *, queries: Sequence[str] = (),
                        filters: Optional[Dict[str, str]] = None, reranker_threshold: Optional[float] = None,
                        max_output_size: int = 20_000, reasoning_effort: Optional[str] = None,
                        output_mode: Optional[str] = None, **user) -> Iterator[Dict[str, Any]]:
        """retrieve() as events: {"type": "references", "references": [...]}, then {"type": "text", "text": ...}
        for each piece of the answer, then {"type": "done", "result": RetrievalResult}."""
        kb, mode, content, refs, activity, conversation = self._retrieve(
            question, queries, filters, reranker_threshold, max_output_size, reasoning_effort, output_mode, user)
        yield {"type": "references", "references": refs}
        if mode == "answerSynthesis":
            parts, t = [], time.perf_counter()
            for piece in self._llm(kb).stream(self._answer_messages(kb, conversation, content)):
                parts.append(piece)
                yield {"type": "text", "text": piece}
            text = "".join(parts)
            activity.append({"id": len(activity), "type": "answer", "elapsed_ms": _ms(t)})
        else:
            text = json.dumps(content, ensure_ascii=False, default=str)
            yield {"type": "text", "text": text}
        yield {"type": "done", "result": RetrievalResult(text=text, references=refs, activity=activity)}

    def close(self):
        self._pool.shutdown(wait=False)
        for c in self._clients.values():
            c.close()
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _snippet(item: dict) -> str:
    text = item.get("chunk") or item.get("content") or item.get("snippet")
    if not text:
        text = max((v for k, v in item.items() if isinstance(v, str) and not k.startswith("@")), key=len, default="")
    return str(text)[:200]


__all__ = ["KnowledgeBaseClient", *_models.__all__]
