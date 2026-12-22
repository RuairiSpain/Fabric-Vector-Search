"""Agentic retrieval (Foundry IQ style) over Fabric vector indexes and other knowledge sources.

reasoning effort   minimal  the intents (or the last user message) run as-is
                   low      a chat model plans up to 3 focused sub-queries from the conversation
                   medium   up to 5 sub-queries, then one follow-up round when the model finds gaps
sources            searchIndex, indexedOneLake / azureBlob (generated index), remoteSharePoint
                   (Graph search as the user), web (your search callable)
output             extractiveData (JSON passages with ref_id) or answerSynthesis (an answer with
                   [ref_id:N] citations); retrieve_stream() streams activity, references and the
                   answer as it is generated
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .._capabilities import _Profiled, require_preview
from .._http import HttpPipeline
from ..identity import OnBehalfOf, wrap
from ..indexes._index_client import _Registry, _conn
from ..models import VectorizableTextQuery
from .models import *  # noqa: F401,F403
from .models import (KnowledgeBaseActivityRecord, KnowledgeBaseMessage, KnowledgeBaseMessageTextContent,
                     KnowledgeBaseRemoteSharePointReference, KnowledgeBaseRetrievalRequest,
                     KnowledgeBaseRetrievalResponse, KnowledgeBaseSearchIndexReference, KnowledgeBaseWebReference)
from ._sources import generated_names, sharepoint_search, web_search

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


def _kind(v) -> Optional[str]:
    if v is None:
        return None
    v = getattr(v, "kind", v)
    return str(getattr(v, "value", v))


class KnowledgeBaseRetrievalClient(_Profiled):
    def __init__(self, endpoint: str, knowledge_base_name: str, credential, *, database: Optional[str] = None,
                 max_workers: int = 8, fabric_connection=None, on_behalf_of: Optional[OnBehalfOf] = None,
                 fabric_llm: Optional[Callable] = None, fabric_web_search: Optional[Callable] = None, **kwargs):
        self._capture_profile()
        self._endpoint, self._cred = endpoint, credential
        self.knowledge_base_name = knowledge_base_name
        self._search_client_factory = kwargs.pop("fabric_search_client_factory", None)
        self._kw = dict(kwargs, database=database, on_behalf_of=on_behalf_of, fabric_llm=fabric_llm)
        self._reg = _Registry(_conn(endpoint, credential, database, kwargs.get("audience"), kwargs.get("transport"),
                                    3, 30.0, fabric_connection))
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._clients: Dict[str, Any] = {}
        self._obo = on_behalf_of
        self._llm_override = fabric_llm
        self._web = fabric_web_search
        self._http = getattr(self._reg.conn, "http", None) or HttpPipeline(transport=kwargs.get("transport"))
        self._wcred = wrap(credential)

    # ------------------------------------------------------------------ helpers
    def _client(self, index_name: str):
        if index_name not in self._clients:
            if self._search_client_factory:
                self._clients[index_name] = self._search_client_factory(index_name)
            else:
                from .._search_client import SearchClient
                kw = {k: v for k, v in self._kw.items() if v is not None and k != "fabric_connection"}
                self._clients[index_name] = SearchClient._from_profile(
                    self._preview_enabled, self._endpoint, index_name, self._cred, **kw)
        return self._clients[index_name]

    def _llm(self, kb):
        from .._query.chat import ChatModel
        params = (kb.models or [None])[0]
        m = ChatModel.from_params(self._http, self._wcred, params, override=self._llm_override)
        if m is None or not m.available:
            raise ValueError("this reasoning effort / output mode needs a chat model: set models=[KnowledgeBaseAzureOpenAIModel"
                             "(...)] on the knowledge base, or fabric_llm= on the client")
        return m

    @staticmethod
    def _conversation(req) -> Tuple[str, str]:
        msgs = req.messages or []
        conv = "\n".join(f"{m.role}: {' '.join(c.text for c in m.content if getattr(c, 'text', None))}" for m in msgs)
        users = [m for m in msgs if m.role == "user"]
        last = " ".join(c.text for c in users[-1].content if getattr(c, "text", None)) if users else ""
        return conv, last

    def _plan(self, kb, req, effort: str, sources, activity) -> List[str]:
        conv, last = self._conversation(req)
        if req.intents:
            return [i.search for i in req.intents]
        if effort == "minimal":
            return [last] if last else []
        t = time.perf_counter()
        n = 3 if effort == "low" else 5
        src = "\n".join(f"- {ks.name} ({ks.kind}): {ks.description or ''}" for ks in sources)
        out = self._llm(kb).complete_json([{"role": "user", "content": _PLAN.format(
            instructions=kb.retrieval_instructions or "", sources=src, conversation=conv or last, n=n)}])
        qs = [str(x).strip() for x in out.get("queries", []) if str(x).strip()][:n] or ([last] if last else [])
        activity.append(KnowledgeBaseActivityRecord(id=len(activity), type="modelQueryPlanning",
                                                    elapsed_ms=round((time.perf_counter() - t) * 1000, 2), queries=qs))
        return qs

    # ------------------------------------------------------------------ one search per (source, query)
    def _search(self, job, params, qsa) -> Tuple[Any, str, List[dict], float]:
        ks, qtext = job
        t = time.perf_counter()
        kind = ks.kind
        if kind == "remoteSharePoint":
            ucred = self._obo.credential_for(qsa) if (self._obo is not None and qsa) else None
            items = sharepoint_search(self._http, ucred, qtext, ks.remote_share_point_parameters)
            return ks, qtext, items, (time.perf_counter() - t) * 1000
        if kind == "web":
            items = web_search(self._web, qtext, ks.web_parameters)
            return ks, qtext, items, (time.perf_counter() - t) * 1000
        if kind == "searchIndex":
            sip = ks.search_index_parameters
            index_name, sem_name, fields = sip.search_index_name, sip.semantic_configuration_name, \
                [f.name for f in (sip.source_data_fields or [])] or None
        else:
            index_name, sem_name, fields = generated_names(ks.name)["index"], "ks-semantic", ["uid", "title", "chunk", "url"]
        p = params.get(ks.name)
        client = self._client(index_name)
        idx = client._index(client._rt.read_policy({"query_source_authorization": qsa}).cred)
        kw: Dict[str, Any] = {"top": 10, "select": fields, "query_source_authorization": qsa}
        if p is not None and p.filter_add_on:
            kw["filter"] = p.filter_add_on
        vf = [f for f in idx.vector_fields() if idx.profile_for(f)[2] is not None or client._rt.vectorizer.override]
        if vf:
            kw["vector_queries"] = [VectorizableTextQuery(text=qtext, k_nearest_neighbors=50, fields=vf[0].name)]
        sem = idx.semantic_configuration(sem_name)
        if sem is not None and (sem.fabric_reranker is not None or client._rt.reranker.override):
            kw["query_type"] = "semantic"
            kw["semantic_configuration_name"] = sem.name
        items = list(client.search(qtext if idx.searchable_fields() else None, **kw))
        for it in items:
            it["__key"] = it.get(idx.key_field.name)
        return ks, qtext, items, (time.perf_counter() - t) * 1000

    def _retrieve(self, req, qsa):
        kb = self._reg.one("knowledgeBase", self.knowledge_base_name)
        effort = _kind(req.retrieval_reasoning_effort) or _kind(kb.retrieval_reasoning_effort) or "minimal"
        if effort not in ("minimal", "low", "medium"):
            raise ValueError("reasoning effort must be minimal, low or medium")
        mode = _kind(req.output_mode) or _kind(kb.output_mode) or "extractiveData"
        if mode not in ("extractiveData", "answerSynthesis"):
            raise ValueError("output_mode must be extractiveData or answerSynthesis")
        sources = [self._reg.one("knowledgeSource", ref.name) for ref in kb.knowledge_sources]
        params = {p.knowledge_source_name: p for p in (req.knowledge_source_params or [])}
        activity: List[KnowledgeBaseActivityRecord] = []
        queries = self._plan(kb, req, effort, sources, activity)
        if not queries:
            raise ValueError("give intents= or messages= with a user message")
        merged, seen = [], set()
        self._run_round(sources, queries, params, qsa, activity, merged, seen)
        if effort == "medium":
            _, last = self._conversation(req)
            found = "\n".join(f"{i}: {m[3].get('title') or ''} - {str(m[3].get('chunk') or m[3].get('content') or m[3].get('snippet') or '')[:200]}"
                              for i, m in enumerate(sorted(merged, key=lambda x: (-x[0], -x[1]))[:15]))
            t = time.perf_counter()
            more = self._llm(kb).complete_json([{"role": "user", "content": _FOLLOW.format(
                question=last or " ".join(queries), found=found or "(nothing)", n=3)}]).get("queries", [])
            more = [str(q).strip() for q in more if str(q).strip() and str(q).strip() not in queries][:3]
            activity.append(KnowledgeBaseActivityRecord(id=len(activity), type="modelQueryPlanning",
                                                        elapsed_ms=round((time.perf_counter() - t) * 1000, 2),
                                                        queries=more, round=2))
            if more:
                self._run_round(sources, more, params, qsa, activity, merged, seen)
        merged.sort(key=lambda x: (-x[0], -x[1]))
        budget = int(req.max_output_size or 5000 * 4)   # characters (~5k tokens)
        content, refs, used = [], [], 0
        for ref_id, (rr, sc, act, it, ks) in enumerate(merged):
            src = {k: v for k, v in it.items() if not k.startswith("@search.") and not k.startswith("__")}
            text = json.dumps(src, ensure_ascii=False, default=str)
            if used + len(text) > budget and content:
                break
            used += len(text)
            content.append({"ref_id": ref_id, **src})
            if ks.kind == "remoteSharePoint":
                refs.append(KnowledgeBaseRemoteSharePointReference(id=str(ref_id), activity_source=act,
                                                                   web_url=it.get("url"), title=it.get("title"),
                                                                   source_data=src, score=sc))
            elif ks.kind == "web":
                refs.append(KnowledgeBaseWebReference(id=str(ref_id), activity_source=act, url=it.get("url"),
                                                      title=it.get("title"), source_data=src, score=sc))
            else:
                refs.append(KnowledgeBaseSearchIndexReference(id=str(ref_id), activity_source=act,
                                                              doc_key=str(it.get("__key")),
                                                              reranker_score=None if rr < 0 else rr, score=sc,
                                                              source_data=src))
        return kb, mode, content, refs, activity

    def _run_round(self, sources, queries, params, qsa, activity, merged, seen):
        jobs = [(ks, q) for ks in sources for q in queries]
        for ks, qtext, items, ms in self._pool.map(lambda j: self._search(j, params, qsa), jobs):
            act = len(activity)
            activity.append(KnowledgeBaseActivityRecord(id=act, type=ks.kind, elapsed_ms=round(ms, 2),
                                                        knowledge_source_name=ks.name, search=qtext, count=len(items)))
            thr = getattr(params.get(ks.name), "reranker_threshold", None)
            for rank, it in enumerate(items):
                rr = it.get("@search.reranker_score")
                if thr is not None and rr is not None and rr < thr:
                    continue
                ident = (ks.name, it.get("__key") or it.get("url") or it.get("id"))
                if ident in seen:
                    continue
                seen.add(ident)
                sc = it.get("@search.score")
                if sc is None:
                    sc = 1.0 / (60 + rank + 1)       # SharePoint / web: rank-based score
                merged.append((rr if rr is not None else -1.0, float(sc), act, it, ks))

    def _answer_messages(self, kb, req, content):
        conv, last = self._conversation(req)
        if not conv:
            conv = "user: " + " ".join(i.search for i in (req.intents or []))
        return [{"role": "user", "content": _ANSWER.format(
            instructions=kb.answer_instructions or "", sources=json.dumps(content, ensure_ascii=False, default=str),
            conversation=conv)}]

    # ------------------------------------------------------------------ public API
    def retrieve(self, retrieval_request: KnowledgeBaseRetrievalRequest, *,
                 query_source_authorization: Optional[str] = None, **kwargs) -> KnowledgeBaseRetrievalResponse:
        require_preview("knowledge_base_retrieval", enabled=self._preview_enabled)
        kb, mode, content, refs, activity = self._retrieve(retrieval_request, query_source_authorization)
        if mode == "answerSynthesis":
            t = time.perf_counter()
            text = self._llm(kb).complete(self._answer_messages(kb, retrieval_request, content))
            activity.append(KnowledgeBaseActivityRecord(id=len(activity), type="modelAnswerSynthesis",
                                                        elapsed_ms=round((time.perf_counter() - t) * 1000, 2)))
        else:
            text = json.dumps(content, ensure_ascii=False, default=str)
        msg = KnowledgeBaseMessage(role="assistant", content=[KnowledgeBaseMessageTextContent(text=text)])
        return KnowledgeBaseRetrievalResponse(response=[msg], activity=activity, references=refs)

    def retrieve_stream(self, retrieval_request: KnowledgeBaseRetrievalRequest, *,
                        query_source_authorization: Optional[str] = None, **kwargs) -> Iterator[Dict[str, Any]]:
        """Events: {"type": "activity", "activity": [...]}, {"type": "references", "references": [...]},
        {"type": "answer_delta", "delta": "..."} (answerSynthesis) or {"type": "extractive", "text": ...},
        then {"type": "done", "response": KnowledgeBaseRetrievalResponse}."""
        require_preview("knowledge_base_streaming", enabled=self._preview_enabled)
        return self._stream(retrieval_request, query_source_authorization)

    def _stream(self, retrieval_request, query_source_authorization):
        kb, mode, content, refs, activity = self._retrieve(retrieval_request, query_source_authorization)
        yield {"type": "activity", "activity": [a.as_dict() for a in activity]}
        yield {"type": "references", "references": [r.as_dict() for r in refs]}
        if mode == "answerSynthesis":
            parts = []
            t = time.perf_counter()
            for delta in self._llm(kb).stream(self._answer_messages(kb, retrieval_request, content)):
                parts.append(delta)
                yield {"type": "answer_delta", "delta": delta}
            text = "".join(parts)
            activity.append(KnowledgeBaseActivityRecord(id=len(activity), type="modelAnswerSynthesis",
                                                        elapsed_ms=round((time.perf_counter() - t) * 1000, 2)))
        else:
            text = json.dumps(content, ensure_ascii=False, default=str)
            yield {"type": "extractive", "text": text}
        msg = KnowledgeBaseMessage(role="assistant", content=[KnowledgeBaseMessageTextContent(text=text)])
        yield {"type": "done", "response": KnowledgeBaseRetrievalResponse(response=[msg], activity=activity,
                                                                         references=refs)}

    def close(self):
        self._pool.shutdown(wait=False)
        for c in self._clients.values():
            c.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


KnowledgeAgentRetrievalClient = KnowledgeBaseRetrievalClient   # earlier preview name
