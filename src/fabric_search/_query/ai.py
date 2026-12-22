"""Query vectorization and semantic reranking, called from the client with the client's
Entra ID credential (managed identity / service principal) - no keys in index definitions.

Speed: embeddings are cached in a small LRU keyed by (model, dimensions, text), so paging,
retries and repeated questions do not pay the embedding round trip again.
"""
from __future__ import annotations

import json
import math
import re
import threading
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Sequence

from .._destinations import AML_AUDIENCE, custom_headers, vectorizer_destinations, vectorizer_target
from ..exceptions import HttpResponseError
from .._http import HttpPipeline
from ..identity import COGNITIVE_SERVICES_SCOPE, auth_headers, check_cognitive_endpoint, cognitive_headers, wrap

_PROMPT = """You are a search relevance judge. Score how well each passage answers the query.
Scale: 0 = irrelevant, 1 = related but does not answer, 2 = partly answers, 3 = answers, 4 = answers fully and precisely.
Return only JSON: {{"scores": [s1, s2, ...]}} with exactly {n} numbers, in passage order.

Query: {query}

Passages:
{passages}"""


def l2_normalize(v: Sequence[float]) -> List[float]:
    values = [float(x) for x in v]
    scale = max(map(abs, values), default=0.0)
    if scale == 0 or not all(map(math.isfinite, values)):
        raise ValueError("vector has zero or non-finite norm")
    unit_scale = [x / scale for x in values]
    n = math.hypot(*unit_scale)
    return [x / n for x in unit_scale]


_GUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def check_webapi_target(url: str, resource: Optional[str], allowed_hosts: Sequence[str] = ()) -> None:
    """Check a custom HTTP target's shape. This is not an operator authorization policy."""
    from urllib.parse import urlsplit
    u = urlsplit(url or "")
    host = (u.hostname or "").lower()
    if not host or not (u.scheme == "https" or u.scheme == "http" and host in ("localhost", "127.0.0.1", "::1")):
        raise ValueError(f"custom Web API vectorizer URL must use https: {url!r}")
    if allowed_hosts and host not in {h.lower() for h in allowed_hosts}:
        raise ValueError(f"custom Web API host {host!r} is not in the allowed hosts")
    if resource:
        r = resource[:-len("/.default")] if resource.endswith("/.default") else resource
        origin = f"{u.scheme}://{u.netloc}".lower()
        if not (r.lower().startswith("api://") or _GUID.match(r) or r.rstrip("/").lower() == origin):
            raise ValueError(f"custom Web API authResourceId {resource!r} must be an api:// URI, an application "
                             f"id, or the API's own origin {origin!r}")


class _LRU:
    def __init__(self, size: int):
        self.size, self.d, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.size:
                self.d.popitem(last=False)


class QueryVectorizer:
    """Turns VectorizableTextQuery text into a vector with the vectorizer from the index."""

    def __init__(self, pipeline: HttpPipeline, credential, cache_size: int = 2048,
                 override: Optional[Callable[[str, object], Sequence[float]]] = None,
                 allowed_destinations=None):
        self.http, self.cred, self.cache = pipeline, credential, _LRU(cache_size)
        self.override = override  # fn(text, vectorizer_definition) -> vector (custom models, tests)
        self._approved_destinations = vectorizer_destinations(allowed_destinations)

    def _remote_target(self, vectorizer):
        if vectorizer is not None:
            if vectorizer.kind == "aml":
                p = vectorizer.aml_parameters
                resource = AML_AUDIENCE if p.resource_id is None else p.resource_id
                url = p.scoring_uri
                return url, vectorizer_target(url, resource, self._approved_destinations), {}
            if vectorizer.kind == "customWebApi":
                p = vectorizer.web_api_parameters
                url = p.url
                scope = vectorizer_target(url, p.auth_resource_id, self._approved_destinations)
                h = custom_headers(p.http_headers, has_token=True)
                if any(k.lower() in {"api-key", "x-api-key", "ocp-apim-subscription-key",
                                     "x-ms-query-source-authorization"} for k in h):
                    raise ValueError("vectorizer credentials cannot be configured in HTTP headers")
                return url, scope, h
        return None

    def _remote_post(self, target, body):
        url, scope, headers = target
        if scope is not None:
            headers.update(auth_headers(self.cred, scope))
        return self.http.send("POST", url, headers, json_body=body).json()

    def check_vectorizer(self, vectorizer, *, image=False):
        if image:
            if self.override_image is not None:
                return
            if vectorizer is None:
                raise ValueError("image queries need a multimodal vectorizer (AIServicesVisionVectorizer, "
                                 "AzureMachineLearningVectorizer or a WebApiVectorizer) on the field's profile")
            if vectorizer.kind not in ("aiServicesVision", "aml", "customWebApi"):
                raise ValueError(f"vectorizer {vectorizer.vectorizer_name} ({vectorizer.kind}) does not embed images")
        elif self.override is None:
            if vectorizer is None:
                raise ValueError("VectorizableTextQuery needs a vectorizer on the field's vector search profile "
                                 "(or pass vectorizer= to the SearchClient)")
            if vectorizer.kind not in ("azureOpenAI", "customWebApi", "aiServicesVision", "aml"):
                raise ValueError(f"unknown vectorizer kind {vectorizer.kind}")
        else:
            return
        if vectorizer.kind == "azureOpenAI":
            check_cognitive_endpoint(vectorizer.parameters.resource_url)
        elif vectorizer.kind == "aiServicesVision":
            check_cognitive_endpoint(vectorizer.ai_services_vision_parameters.resource_uri)
        target = self._remote_target(vectorizer)
        if target is not None and target[1] is not None and not callable(getattr(self.cred, "token", None)):
            raise ValueError("an approved vectorizer audience requires an SDK token credential")
        return target

    def embed(self, text: str, vectorizer, *, cache=True) -> List[float]:
        target = self.check_vectorizer(vectorizer)
        key = (repr(vectorizer.as_dict()) if vectorizer is not None else "", text)
        hit = self.cache.get(key) if cache else None
        if hit is not None:
            return hit
        if self.override is not None:
            vec = list(self.override(text, vectorizer))
        elif vectorizer.kind == "azureOpenAI":
            p = vectorizer.parameters
            url = (f"{p.resource_url.rstrip('/')}/openai/deployments/{p.deployment_name}/embeddings"
                   f"?api-version={p.api_version}")
            body = {"input": [text]}
            if p.dimensions:
                body["dimensions"] = int(p.dimensions)
            r = self.http.send("POST", url, cognitive_headers(self.cred, url), json_body=body)
            vec = r.json()["data"][0]["embedding"]
        elif vectorizer.kind == "customWebApi":
            vec = self._webapi(target, {"text": text})
        elif vectorizer.kind == "aiServicesVision":
            vec = self._vision(vectorizer, "vectorizeText", {"text": text})
        elif vectorizer.kind == "aml":
            vec = self._aml(target, {"texts": [text], "input_type": "search_query"})
        vec = [float(x) for x in vec]
        if cache:
            self.cache.put(key, vec)
        return vec


    # ---------------------------------------------------------------- multimodal (tier 3)
    def embed_image(self, vectorizer, url: Optional[str] = None, base64_image: Optional[str] = None,
                    *, cache=True) -> List[float]:
        if not url and not base64_image:
            raise ValueError("an image query needs url= or base64_image=")
        target = self.check_vectorizer(vectorizer, image=True)
        key = (repr(vectorizer.as_dict()) if vectorizer is not None else "", "img", url or base64_image[:64] +
               str(len(base64_image)))
        hit = self.cache.get(key) if cache else None
        if hit is not None:
            return hit
        if self.override_image is not None:
            vec = list(self.override_image(url, base64_image, vectorizer))
        elif vectorizer.kind == "aiServicesVision":
            if url:
                vec = self._vision(vectorizer, "vectorizeImage", {"url": url})
            else:
                import base64
                vec = self._vision(vectorizer, "vectorizeImage", base64.b64decode(base64_image), binary=True)
        elif vectorizer.kind == "aml":
            img = url or ("data:image/png;base64," + base64_image)
            vec = self._aml(target, {"images": [img], "input_type": "image"})
        elif vectorizer.kind == "customWebApi":
            vec = self._webapi(target, {"imageUrl": url} if url else {"imageBinary": {"data": base64_image}})
        vec = [float(x) for x in vec]
        if cache:
            self.cache.put(key, vec)
        return vec

    override_image: Optional[Callable] = None

    def _webapi(self, target, data: dict) -> List[float]:
        result = self._remote_post(target, {"values": [{"recordId": "0", "data": data}]})
        return result["values"][0]["data"]["vector"]

    def _vision(self, vectorizer, op: str, payload, binary: bool = False) -> List[float]:
        p = vectorizer.ai_services_vision_parameters
        url = (f"{p.resource_uri.rstrip('/')}/computervision/retrieval:{op}?api-version={p.api_version}"
               f"&model-version={p.model_version}")
        h = cognitive_headers(self.cred, url)
        if binary:
            h["Content-Type"] = "application/octet-stream"
            r = self.http.send("POST", url, h, body=payload)
        else:
            r = self.http.send("POST", url, h, json_body=payload)
        return r.json()["vector"]

    def _aml(self, target, body: dict) -> List[float]:
        j = self._remote_post(target, body)
        emb = j.get("embeddings") if isinstance(j, dict) else j
        if isinstance(emb, dict):                     # Cohere v3: {"float": [[...]]}
            emb = emb.get("float") or next(iter(emb.values()))
        if isinstance(j, dict) and "data" in j:       # OpenAI-style
            emb = [d["embedding"] for d in j["data"]]
        return emb[0]


class QueryRewriter:
    """query_rewrites='generative|count-N': N alternative phrasings from a chat model. The original
    query always runs too; rewrites add text and vector legs that are fused with RRF."""

    PROMPT = ("Rewrite the search query into {n} different, short search queries that keep its meaning "
              "(synonyms, expanded acronyms, corrected spelling, alternative phrasing). "
              'Return JSON {{"rewrites": ["...", ...]}} only.\n\nQuery: {q}')

    def __init__(self, llm, cache_size: int = 1024):
        self.llm, self.cache = llm, _LRU(cache_size)

    def rewrite(self, query: str, n: int) -> List[str]:
        key = (query, n)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        out = self.llm.complete_json([{"role": "user", "content": self.PROMPT.format(n=n, q=query)}]).get("rewrites") or []
        seen, res = {query.strip().lower()}, []
        for r in out:
            r = str(r).strip()
            if r and r.lower() not in seen:
                seen.add(r.lower())
                res.append(r)
        res = res[:n]
        self.cache.put(key, res)
        return res


class Speller:
    """query_speller='lexicon': corrects query words that are not in the index vocabulary, to the
    most frequent vocabulary word within edit distance 2 (symmetric-delete lookup)."""

    def __init__(self, vocab: Dict[str, int], max_distance: int = 2):
        self.vocab, self.d = vocab, max_distance
        self.deletes: Dict[str, List[str]] = {}
        for w in vocab:
            if len(w) < 3:
                continue
            for x in self._edits1(w) | {w}:
                self.deletes.setdefault(x, []).append(w)

    @staticmethod
    def _edits1(w: str) -> set:
        return {w[:i] + w[i + 1:] for i in range(len(w))}

    def correct_word(self, w: str) -> str:
        lw = w.lower()
        if lw in self.vocab or len(lw) < 3 or not lw.isalpha():
            return w
        from .lucene import damerau
        cands = set()
        for x in self._edits1(lw) | {lw}:
            cands.update(self.deletes.get(x, ()))
        if self.d >= 2:
            for x in self._edits1(lw):
                for y in self._edits1(x):
                    cands.update(self.deletes.get(y, ()))
        best = None
        for c in cands:
            dist = damerau(lw, c, self.d)
            if dist <= self.d:
                k = (dist, -self.vocab[c], c)
                if best is None or k < best[0]:
                    best = (k, c)
        return best[1] if best else w

    def correct(self, text: str):
        changes = {}

        def fix(m):
            w = m.group(0)
            c = self.correct_word(w)
            if c != w:
                changes[w] = c
            return c
        out = re.sub(r"[^\W\d_]+", fix, text or "")
        return out, changes


class SemanticReranker:
    """query_type='semantic': re-scores the top window 0-4 (same scale as the AI Search
    semantic ranker's @search.reranker_score) with the reranker in the semantic configuration,
    or with the reranker= passed to the client: a Reranker (FeatureReranker, OnnxCrossEncoder,
    CascadeReranker, CachedReranker) or any fn(query, [passages]) -> [scores].

    Rerankers built from FabricRerankerParameters are built once per configuration and reused,
    so models load once and score caches persist across queries."""

    def __init__(self, pipeline: HttpPipeline, credential,
                 override: Optional[Callable[[str, List[str]], Sequence[float]]] = None, max_chars: int = 1200):
        self.http, self.cred, self.max_chars = pipeline, credential, max_chars
        from .rerank import as_reranker
        self.override = as_reranker(override) if override is not None else None
        self._built: Dict[str, object] = {}
        self._lock = threading.Lock()
        self.last_trace: list = []

    @staticmethod
    def parse_scores(content: str, n: int) -> List[float]:
        m = re.search(r"\{.*\}", content, re.S)
        scores = json.loads(m.group(0) if m else content)["scores"]
        out = [min(4.0, max(0.0, float(x))) for x in scores][:n]
        return out + [0.0] * (n - len(out))

    # ---- network kinds
    def _web(self, params, query: str, passages: List[str]) -> List[float]:
        check_webapi_target(params.url, None)          # https (passages leave the process)
        r = self.http.send("POST", params.url, {}, json_body={"query": query, "documents": passages})
        return [float(x) for x in r.json()["scores"]]

    def _chat(self, params, query: str, passages: List[str]) -> List[float]:
        text = "\n".join(f"[{i + 1}] {(d or '')[:self.max_chars]}" for i, d in enumerate(passages))
        url = (f"{params.resource_url.rstrip('/')}/openai/deployments/{params.deployment_name}/chat/completions"
               f"?api-version={params.api_version}")
        body = {"messages": [{"role": "user", "content": _PROMPT.format(n=len(passages), query=query, passages=text)}],
                "temperature": 0, "response_format": {"type": "json_object"}}
        r = self.http.send("POST", url, cognitive_headers(self.cred, url), json_body=body)
        try:
            return self.parse_scores(r.json()["choices"][0]["message"]["content"], len(passages))
        except (KeyError, ValueError, IndexError) as e:
            raise HttpResponseError(f"reranker returned an unreadable answer: {e}") from e

    def _remote(self, params):
        from .rerank import Reranker, best_window, parallel_score
        outer = self
        call = outer._web if params.kind == "webApi" else outer._chat

        class _Remote(Reranker):
            name = params.kind

            def score(self, query, passages, hits=None):
                if params.passage_words:
                    passages = [best_window(query, p, params.passage_words) for p in passages]
                return parallel_score(lambda chunk: call(params, query, chunk), passages,
                                      params.parallel_requests or 1)
        return _Remote()

    def build(self, params):
        """The reranker for a FabricRerankerParameters, built once and reused."""
        from .rerank import from_parameters
        key = json.dumps(params.as_dict() if hasattr(params, "as_dict") else vars(params), sort_keys=True, default=str)
        with self._lock:
            r = self._built.get(key)
            if r is None:
                r = from_parameters(params, self._remote)
                self._built[key] = r
        return r

    def rank(self, query: str, passages: List[str], params, hits: Optional[List[dict]] = None):
        """(scores, order) for the passages. order lists passage positions best first."""
        if not passages:
            return [], []
        self.check_config(params)
        if self.override is not None:
            r = self.override
        else:
            r = self.build(params)
        scores, order = r.rank(query, passages, hits)
        inner = getattr(r, "inner", r)
        self.last_trace = list(getattr(inner, "last_trace", []) or [])
        return [float(x) for x in scores], list(order)

    def check_config(self, params):
        if self.override is not None:
            return
        self.check_parameters(params)

    @staticmethod
    def check_parameters(params):
        """Check a selected built-in reranker without credentials, transport, or model loading."""
        if params is None:
            raise ValueError("query_type='semantic' needs fabric_reranker on the semantic configuration "
                             "(or pass reranker= to the SearchClient)")
        from .rerank import FeatureReranker
        from ..indexes.models import FabricRerankerParameters

        def check(p, *, stage=False):
            kind = getattr(p, "kind", None)
            if kind not in FabricRerankerParameters.KINDS:
                raise ValueError("unknown semantic reranker kind")
            if p.window is None or int(p.window) <= 0:
                raise ValueError("window must be a positive number of passages")
            if p.parallel_requests is not None and p.parallel_requests < 1:
                raise ValueError("parallel_requests must be >= 1")
            if p.cache_size is not None and p.cache_size < 0:
                raise ValueError("reranker cache_size must be >= 0")
            if kind == "azureOpenAIChat":
                if not (p.resource_url and p.deployment_name):
                    raise ValueError("azureOpenAIChat reranker needs resource_url and deployment_name")
                check_cognitive_endpoint(p.resource_url)
            elif kind == "webApi":
                if not p.url:
                    raise ValueError("webApi reranker needs url")
                check_webapi_target(p.url, None)
            elif kind == "onnxCrossEncoder":
                if not (p.model_path and p.tokenizer_path):
                    raise ValueError("OnnxCrossEncoder needs model_path and tokenizer_path")
            elif kind == "feature":
                FeatureReranker.check_weights(p.feature_weights)
            else:
                if stage:
                    raise ValueError("cascades cannot be nested")
                if not p.stages:
                    raise ValueError("cascade needs stages=[FabricRerankerParameters(...), ...]")
                for child in p.stages:
                    check(child, stage=True)
                windows = [int(child.window) for child in p.stages]
                if windows[0] > int(p.window) or windows != sorted(windows, reverse=True):
                    raise ValueError("cascade stage windows must not grow and must fit inside window")

        check(params)

    def score(self, query: str, passages: List[str], params, hits: Optional[List[dict]] = None) -> List[float]:
        return self.rank(query, passages, params, hits)[0]


def wrap_credential(c):
    return wrap(c)
