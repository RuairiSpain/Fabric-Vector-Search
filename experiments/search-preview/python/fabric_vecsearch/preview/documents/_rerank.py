"""Dedicated rerankers: fast alternatives to the LLM judge for query_type='semantic'.

The LLM reranker (kind='azureOpenAIChat') costs one chat call per query, typically several
hundred ms to over a second for 50 passages. This module adds rerankers that run inside the
caller's process, so they need no network call:

  FeatureReranker      a learned linear model over lexical and retrieval features
                       (query-term coverage, BM25 within the window, phrase, proximity,
                       position, retrieval score). A few ms for 50 passages in CPython.
                       Trainable with fit() from labelled queries.
  OnnxCrossEncoder     a cross-encoder (for example ms-marco-MiniLM-L-6-v2, bge-reranker-base)
                       exported to ONNX and int8-quantized, run with onnxruntime on CPU. Gives
                       near-LLM quality at tens of ms.
  CascadeReranker      chains stages, each over a smaller window: for example the feature model
                       over 50, the cross-encoder over 20, optionally the LLM over 5. It can stop
                       early when the leader is clear.
  CachedReranker       an LRU + TTL cache keyed by (query, passage hash). Repeated queries and
                       pagination re-use their scores.
  best_window()        query-aware passage trimming. Keeps the densest run of query terms rather
                       than the first N characters, so a model can read fewer tokens with no
                       loss of quality (cross-encoder cost grows faster than linearly with length).

Every reranker returns scores on the AI Search 0-4 scale (@search.rerankerScore), so
reranker thresholds and answers keep working unchanged. rank() also returns the final order:
a cascade's later stages decide the order of their survivors.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ._text import ENGLISH_STOP_WORDS

_WORD = re.compile(r"\w+", re.UNICODE)
_PUNCT = "\"'.,;:!?()[]{}<>-_/\\|*`~@#$%^&+="
_STEMMER = None


@lru_cache(maxsize=200_000)
def _stem(w: str) -> str:
    global _STEMMER
    if _STEMMER is None:
        from ._analysis import PorterStemmer
        _STEMMER = PorterStemmer()
    return _STEMMER.stem(w) if w.isascii() and w.isalpha() else w


def terms(text: str, stop: bool = True) -> List[str]:
    words = _WORD.findall((text or "").lower())
    if stop:
        return [_stem(w) for w in words if w not in ENGLISH_STOP_WORDS]
    return [_stem(w) for w in words]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def to_scale(p: float) -> float:
    """Probability (0-1) to the 0-4 reranker scale."""
    return max(0.0, min(4.0, 4.0 * p))


# ------------------------------------------------------------------ passage trimming
def best_window(query: str, text: str, max_words: int = 160) -> str:
    """The max_words-word span of text with the most query-term hits (ties: earliest).
    Short texts come back unchanged. O(len(text))."""
    words = (text or "").split()
    if len(words) <= max_words:
        return text or ""
    q = set(terms(query))
    if not q:
        return " ".join(words[:max_words])
    prefixes = {t[:3] for t in q}
    hit = []
    for w in words:
        w = w.lower().strip(_PUNCT)
        hit.append(1 if w[:3] in prefixes and _stem(w) in q else 0)
    cur = sum(hit[:max_words])
    best, best_i = cur, 0
    for i in range(1, len(words) - max_words + 1):
        cur += hit[i + max_words - 1] - hit[i - 1]
        if cur > best:
            best, best_i = cur, i
    return " ".join(words[best_i:best_i + max_words])


# ------------------------------------------------------------------ base
class Reranker:
    """Base class. Subclasses implement score(); rank() adds the order. Instances are also
    callables fn(query, passages) -> scores, so any of them can be passed as reranker= to
    SearchClient."""

    name = "reranker"

    def score(self, query: str, passages: List[str], hits: Optional[List[dict]] = None) -> List[float]:
        raise NotImplementedError

    def rank(self, query: str, passages: List[str], hits: Optional[List[dict]] = None) -> Tuple[List[float], List[int]]:
        s = self.score(query, passages, hits)
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))
        return s, order

    def __call__(self, query: str, passages: List[str]) -> List[float]:
        return self.score(query, passages, None)


class CallableAdapter(Reranker):
    name = "callable"

    def __init__(self, fn: Callable[[str, List[str]], Sequence[float]]):
        self.fn = fn

    def score(self, query, passages, hits=None):
        return [float(x) for x in self.fn(query, passages)] if passages else []


def as_reranker(obj) -> Reranker:
    if isinstance(obj, Reranker):
        return obj
    if callable(obj):
        return CallableAdapter(obj)
    raise TypeError("reranker must be a Reranker or a callable fn(query, passages) -> scores")


# ------------------------------------------------------------------ feature reranker
FEATURES = ("retrieval", "coverage", "bm25", "phrase", "proximity", "position", "density")

# hand-set starting weights: coverage and the retrieval score dominate, phrase and
# proximity break ties. fit() replaces them with weights learned from your labels.
DEFAULT_WEIGHTS = {"retrieval": 2.0, "coverage": 3.2, "bm25": 1.6, "phrase": 1.2, "proximity": 1.0,
                   "position": 0.4, "density": 0.6, "_bias": -3.6}


def query_view(text: str, q_terms: Sequence[str], max_words: int = 0) -> List[Optional[str]]:
    """The passage as a token sequence where each token is its query term or None.
    Only words that share a 3-letter prefix with a query stem are stemmed, which makes this
    several times faster than stemming every word (Porter stems keep the word's first letters)."""
    qset = set(q_terms)
    prefixes = {t[:3] for t in qset}
    words = _WORD.findall((text or "").lower())
    if max_words:
        words = words[:max_words]
    out: List[Optional[str]] = []
    for w in words:
        if w in ENGLISH_STOP_WORDS:
            continue
        if w[:3] in prefixes:
            t = _stem(w)
            out.append(t if t in qset else None)
        else:
            out.append(None)
    return out


def _features(q_terms: List[str], docs: List[List[Optional[str]]], hits: Optional[List[dict]],
              k1: float = 1.2, b: float = 0.75) -> List[Dict[str, float]]:
    n = len(docs)
    qset = list(dict.fromkeys(q_terms))
    tfs = [Counter(t for t in d if t is not None) for d in docs]
    df = Counter(t for tf in tfs for t in tf)
    idf = {t: math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in qset}
    idf_total = sum(idf.values()) or 1.0
    avgdl = (sum(len(d) for d in docs) / n) if n else 1.0
    bigrams = set(zip(q_terms, q_terms[1:]))
    raw = [float(h.get("score") or 0.0) for h in hits] if hits else [0.0] * n
    lo, hi = (min(raw), max(raw)) if raw else (0.0, 0.0)
    out, bm = [], []
    for i, d in enumerate(docs):
        tf = tfs[i]
        dl = len(d) or 1
        present = [t for t in qset if tf[t]]
        cov = sum(idf[t] for t in present) / idf_total
        s_bm = sum(idf[t] * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / avgdl)) for t in present)
        bm.append(s_bm)
        pos = [(j, t) for j, t in enumerate(d) if t is not None]
        if bigrams:
            seen = {(t, u) for (j, t), (k, u) in zip(pos, pos[1:]) if k == j + 1}
            phrase = len(bigrams & seen) / len(bigrams)
        else:
            phrase = 1.0 if present else 0.0
        # proximity: shortest span holding every present query term (sliding window over hits)
        prox = 0.0
        if len(present) >= 2:
            need, have, left, best = len(present), Counter(), 0, None
            for right in range(len(pos)):
                have[pos[right][1]] += 1
                while len(have) == need:
                    span = pos[right][0] - pos[left][0] + 1
                    best = span if best is None or span < best else best
                    lt = pos[left][1]
                    have[lt] -= 1
                    if have[lt] == 0:
                        del have[lt]
                    left += 1
            prox = len(present) / best if best else 0.0
        elif len(present) == 1:
            prox = 1.0
        first = pos[0][0] if pos else None
        position = 1.0 / (1.0 + first / 20.0) if first is not None else 0.0
        dens = min(1.0, len(pos) / dl * 4.0)
        ret = ((raw[i] - lo) / (hi - lo)) if hi > lo else (1.0 if hits else 0.0)
        out.append({"retrieval": ret, "coverage": cov, "phrase": phrase, "proximity": prox,
                    "position": position, "density": dens})
    top = max(bm) if bm and max(bm) > 0 else 1.0
    for f, sc in zip(out, bm):
        f["bm25"] = sc / top
    return out


class FeatureReranker(Reranker):
    """Millisecond-class reranker: logistic model over lexical and retrieval features.
    Features are normalised over the window being reranked (context_dependent), so caches store
    whole windows for it, never single passages.

    Use alone when the LLM is too slow or too costly, or as the first stage of a cascade.
    Weights start at DEFAULT_WEIGHTS; call fit() with your labelled queries (the same
    format relevance_report uses) to learn them. Save them with to_dict() and load them back
    with FeatureReranker(weights=...)."""
    context_dependent = True

    name = "feature"

    @staticmethod
    def check_weights(weights):
        if weights:
            unknown = set(weights) - set(FEATURES) - {"_bias"}
            if unknown:
                raise ValueError(f"unknown feature weights: {sorted(unknown)}")

    def __init__(self, weights: Optional[Dict[str, float]] = None, max_words: int = 200):
        self.check_weights(weights)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.max_words = max_words

    def features(self, query: str, passages: List[str], hits: Optional[List[dict]] = None) -> List[Dict[str, float]]:
        q = terms(query)
        docs = [query_view(p, q, self.max_words) for p in passages]
        return _features(q, docs, hits)

    def _logit(self, f: Dict[str, float]) -> float:
        return self.weights["_bias"] + sum(self.weights[k] * f[k] for k in FEATURES)

    def score(self, query, passages, hits=None):
        if not passages:
            return []
        return [to_scale(_sigmoid(self._logit(f))) for f in self.features(query, passages, hits)]

    def fit(self, examples: Sequence[Tuple[str, List[str], Optional[List[dict]], Sequence[float]]],
            epochs: int = 300, lr: float = 0.5, l2: float = 1e-3) -> Dict[str, float]:
        """examples: (query, passages, hits or None, labels on 0-4). Gradient descent on
        cross-entropy against label/4. Returns the learned weights."""
        rows = []
        for q, ps, hs, ys in examples:
            if len(ps) != len(ys):
                raise ValueError("each example needs one label per passage")
            for f, y in zip(self.features(q, ps, hs), ys):
                rows.append(([f[k] for k in FEATURES], max(0.0, min(1.0, float(y) / 4.0))))
        if not rows:
            raise ValueError("fit() needs at least one labelled passage")
        w = [self.weights[k] for k in FEATURES]
        b = self.weights["_bias"]
        n = float(len(rows))
        for _ in range(epochs):
            gw, gb = [0.0] * len(w), 0.0
            for x, y in rows:
                err = _sigmoid(b + sum(a * c for a, c in zip(w, x))) - y
                gb += err
                for j, xj in enumerate(x):
                    gw[j] += err * xj
            b -= lr * gb / n
            w = [wj - lr * (g / n + l2 * wj) for wj, g in zip(w, gw)]
        self.weights = {k: v for k, v in zip(FEATURES, w)}
        self.weights["_bias"] = b
        return dict(self.weights)

    def to_dict(self) -> Dict[str, float]:
        return dict(self.weights)


# ------------------------------------------------------------------ ONNX cross-encoder
_SESSIONS: Dict[Tuple[str, int], Any] = {}
_SESSIONS_LOCK = threading.Lock()


def _load_session(model_path: str, threads: int):
    key = (model_path, threads)
    with _SESSIONS_LOCK:
        s = _SESSIONS.get(key)
        if s is None:
            try:
                import onnxruntime as ort
            except ImportError as e:  # pragma: no cover - optional dependency
                raise ImportError("OnnxCrossEncoder needs onnxruntime: install fabric-vecsearch-preview[rerank]") from e
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if threads:
                so.intra_op_num_threads = threads
                so.inter_op_num_threads = 1
            s = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
            _SESSIONS[key] = s
        return s


def _load_tokenizer(path: str, max_length: int):
    try:
        from tokenizers import Tokenizer
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("OnnxCrossEncoder needs tokenizers: install fabric-vecsearch-preview[rerank]") from e
    t = Tokenizer.from_file(path)
    t.enable_truncation(max_length=max_length, strategy="only_second")
    t.enable_padding()
    return t


class OnnxCrossEncoder(Reranker):
    """Cross-encoder on CPU with onnxruntime. The model is loaded once per process and shared.

    model_path      the .onnx file. Use quantize_cross_encoder() to make an int8 copy, which is
                    2-3x faster on CPU with a negligible quality loss for MiniLM-class rerankers.
    tokenizer_path  the model's tokenizer.json.
    max_length      tokens per (query, passage) pair. 256 suits chunks of about 200 words;
                    128 with best_window trimming roughly halves the time.
    passage_words   query-aware trimming before tokenizing (0 = off).
    batch_size      pairs per session.run call.
    temperature     logit scale before the sigmoid that maps scores to 0-4.
    session / tokenizer  inject pre-built objects (tests, custom providers).
    """

    name = "onnxCrossEncoder"

    def __init__(self, model_path: Optional[str] = None, tokenizer_path: Optional[str] = None, *,
                 max_length: int = 256, passage_words: int = 160, batch_size: int = 32, threads: int = 0,
                 temperature: float = 1.0, session=None, tokenizer=None):
        if session is None and not model_path:
            raise ValueError("OnnxCrossEncoder needs model_path (or session=)")
        if tokenizer is None and not tokenizer_path:
            raise ValueError("OnnxCrossEncoder needs tokenizer_path (or tokenizer=)")
        self.model_path, self.tokenizer_path = model_path, tokenizer_path
        self.max_length, self.passage_words, self.batch_size = max_length, passage_words, batch_size
        self.threads, self.temperature = threads, temperature
        self._session, self._tokenizer = session, tokenizer

    @property
    def session(self):
        if self._session is None:
            self._session = _load_session(self.model_path, self.threads)
        return self._session

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = _load_tokenizer(self.tokenizer_path, self.max_length)
        return self._tokenizer

    def _run(self, query: str, passages: List[str]) -> List[float]:
        encs = self.tokenizer.encode_batch([(query, p) for p in passages])
        names = {i.name for i in self.session.get_inputs()}
        feed = {"input_ids": [e.ids for e in encs], "attention_mask": [e.attention_mask for e in encs]}
        if "token_type_ids" in names:
            feed["token_type_ids"] = [e.type_ids for e in encs]
        try:
            import numpy as np
            feed = {k: np.asarray(v, dtype=np.int64) for k, v in feed.items() if k in names}
        except ImportError:  # pragma: no cover - only fake sessions run without numpy
            feed = {k: v for k, v in feed.items() if k in names}
        logits = self.session.run(None, feed)[0]
        out = []
        for row in logits:
            row = list(row) if hasattr(row, "__len__") else [row]
            out.append(float(row[-1]))          # (n, 1) regression head or (n, 2) -> positive class
        return out

    def score(self, query, passages, hits=None):
        if not passages:
            return []
        ps = [best_window(query, p, self.passage_words) if self.passage_words else (p or "") for p in passages]
        logits: List[float] = []
        for i in range(0, len(ps), self.batch_size):
            logits.extend(self._run(query, ps[i:i + self.batch_size]))
        return [to_scale(_sigmoid(x / self.temperature)) for x in logits]


def quantize_cross_encoder(src: str, dst: str) -> str:
    """Dynamic int8 quantization of an ONNX cross-encoder (weights int8, activations
    quantized at run time). Run once in a notebook, then store dst in the Lakehouse."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as e:  # pragma: no cover
        raise ImportError("quantize_cross_encoder needs onnxruntime") from e
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
    return dst


# ------------------------------------------------------------------ cascade
class CascadeReranker(Reranker):
    """Runs stages over shrinking windows. stages: [(reranker, window), ...] in order, with
    windows that do not grow, for example [(FeatureReranker(), 50), (cross_encoder, 20),
    (llm, 5)]. Each stage re-orders the top `window` of the previous order. Survivors of a later
    stage stay ahead of the results it did not see, and their score is that stage's score.

    early_exit_margin: stop before the next stage when the current leader's score beats the
    runner-up by at least this margin (0-4 scale) and is at least early_exit_min. A query
    with an obvious answer skips the expensive stages."""

    name = "cascade"
    # A cascade orders passages relative to the window it is given (each stage sees only the head
    # of the previous order), so a cache must score whole windows, never single passages.
    context_dependent = True

    def __init__(self, stages: Sequence[Tuple[Any, int]], early_exit_margin: Optional[float] = None,
                 early_exit_min: float = 3.0):
        if not stages:
            raise ValueError("CascadeReranker needs at least one stage")
        windows = [int(w) for _, w in stages]
        if any(w <= 0 for w in windows) or windows != sorted(windows, reverse=True):
            raise ValueError("cascade windows must be positive and must not grow")
        self.stages = [(as_reranker(r), int(w)) for r, w in stages]
        self.early_exit_margin, self.early_exit_min = early_exit_margin, early_exit_min
        self.last_trace: List[Dict[str, Any]] = []

    def rank(self, query, passages, hits=None):
        n = len(passages)
        order = list(range(n))
        scores = [0.0] * n
        trace = []
        for si, (r, w) in enumerate(self.stages):
            head = order[:w]
            t = time.perf_counter()
            s = r.score(query, [passages[i] for i in head], [hits[i] for i in head] if hits else None)
            for i, sc in zip(head, s):
                scores[i] = float(sc)
            head_sorted = sorted(head, key=lambda i: (-scores[i], order.index(i)))
            order = head_sorted + order[w:]
            trace.append({"stage": si, "reranker": r.name, "window": len(head),
                          "ms": round((time.perf_counter() - t) * 1000, 3)})
            if self.early_exit_margin is not None and si + 1 < len(self.stages) and len(head_sorted) >= 1:
                lead = scores[head_sorted[0]]
                second = scores[head_sorted[1]] if len(head_sorted) > 1 else 0.0
                if lead >= self.early_exit_min and lead - second >= self.early_exit_margin:
                    trace.append({"early_exit_after": si})
                    break
        self.last_trace = trace
        return scores, order

    def score(self, query, passages, hits=None):
        return self.rank(query, passages, hits)[0]


# ------------------------------------------------------------------ cache
class CachedReranker(Reranker):
    """LRU + TTL cache in front of any reranker. Key: (normalised query, sha1 of the passage),
    so a changed document misses. Only the misses go to the inner reranker, in one call.

    Rerankers whose score for a passage depends on the other passages in the window (attribute
    context_dependent, e.g. FeatureReranker normalises retrieval and BM25 features over the window)
    are cached per whole window instead: key = (query, every passage hash and retrieval score). A
    partial hit would otherwise score the misses against a smaller window and change the ranking
    between pages."""

    def __init__(self, inner, size: int = 20_000, ttl_seconds: float = 900.0):
        self.inner = as_reranker(inner)
        self.name = f"cached({self.inner.name})"
        self.size, self.ttl = size, ttl_seconds
        self._d: "OrderedDict[Tuple[str, str], Tuple[float, float]]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def _key(query: str, passage: str) -> Tuple[str, str]:
        return (" ".join((query or "").lower().split()),
                hashlib.sha1((passage or "").encode("utf-8")).hexdigest()[:20])

    def _window_key(self, query, passages, hits) -> Tuple[str, str]:
        h = hashlib.sha1()
        for i, p in enumerate(passages):
            h.update(hashlib.sha1((p or "").encode("utf-8")).digest())
            sc = hits[i].get("score") if hits and i < len(hits) and isinstance(hits[i], dict) else None
            h.update(repr(None if sc is None else round(float(sc), 9)).encode())
        return (" ".join((query or "").lower().split()), "w:" + h.hexdigest()[:24])

    def score(self, query, passages, hits=None):
        if getattr(self.inner, "context_dependent", False):
            k = self._window_key(query, passages, hits)
            now = time.monotonic()
            with self._lock:
                v = self._d.get(k)
                if v is not None and now - v[1] <= self.ttl:
                    self._d.move_to_end(k)
                    self.hits += len(passages)
                    return list(v[0])
            self.misses += len(passages)
            s = [float(x) for x in self.inner.score(query, passages, hits)]
            with self._lock:
                self._d[k] = (tuple(s), now)
                self._d.move_to_end(k)
                while len(self._d) > self.size:
                    self._d.popitem(last=False)
            return s
        keys = [self._key(query, p) for p in passages]
        out: List[Optional[float]] = [None] * len(passages)
        now = time.monotonic()
        with self._lock:
            for i, k in enumerate(keys):
                v = self._d.get(k)
                if v is not None and now - v[1] <= self.ttl:
                    out[i] = v[0]
                    self._d.move_to_end(k)
        miss = [i for i, v in enumerate(out) if v is None]
        self.hits += len(passages) - len(miss)
        self.misses += len(miss)
        if miss:
            s = self.inner.score(query, [passages[i] for i in miss], [hits[i] for i in miss] if hits else None)
            with self._lock:
                for i, sc in zip(miss, s):
                    out[i] = float(sc)
                    self._d[keys[i]] = (float(sc), now)
                    self._d.move_to_end(keys[i])
                while len(self._d) > self.size:
                    self._d.popitem(last=False)
        return [float(x) for x in out]

    def rank(self, query, passages, hits=None):
        if isinstance(self.inner, CascadeReranker):
            return self.inner.rank(query, passages, hits)      # order depends on stages; cache the stages instead
        return super().rank(query, passages, hits)


# ------------------------------------------------------------------ parallel remote calls
def parallel_score(fn: Callable[[List[str]], List[float]], passages: List[str], parallel: int) -> List[float]:
    """Split passages into `parallel` contiguous chunks and score them concurrently. For an
    LLM judge, latency grows with the tokens it reads and writes, so 5 calls of 10 passages
    finish well before 1 call of 50."""
    if parallel <= 1 or len(passages) <= 1:
        return fn(passages)
    k = min(parallel, len(passages))
    base, extra = divmod(len(passages), k)
    chunks, i = [], 0
    for j in range(k):                                  # balanced: sizes differ by at most one
        n = base + (1 if j < extra else 0)
        chunks.append(passages[i:i + n])
        i += n
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        parts = list(ex.map(fn, chunks))
    return [x for p in parts for x in p]


# ------------------------------------------------------------------ from parameters
def from_parameters(params, remote: Callable[[Any], Reranker]) -> Reranker:
    """Build a reranker from FabricRerankerParameters. remote(params) builds the network
    kinds (azureOpenAIChat, webApi), which live on the client runtime."""
    kind = params.kind
    if kind == "feature":
        r: Reranker = FeatureReranker(weights=params.feature_weights)
    elif kind == "onnxCrossEncoder":
        r = OnnxCrossEncoder(params.model_path, params.tokenizer_path, max_length=params.max_length or 256,
                             passage_words=params.passage_words if params.passage_words is not None else 160,
                             batch_size=params.batch_size or 32, threads=params.threads or 0,
                             temperature=params.temperature or 1.0)
    elif kind == "cascade":
        stages = []
        for p in (params.stages or []):
            st = from_parameters(p, remote)
            if params.cache_size and p.cache_size is None and p.kind != "feature":
                st = CachedReranker(st, size=params.cache_size, ttl_seconds=params.cache_ttl_seconds or 900.0)
            stages.append((st, p.window))
        return CascadeReranker(stages, early_exit_margin=params.early_exit_margin,
                               early_exit_min=params.early_exit_min if params.early_exit_min is not None else 3.0)
    else:
        r = remote(params)
    if params.cache_size:
        r = CachedReranker(r, size=params.cache_size, ttl_seconds=params.cache_ttl_seconds or 900.0)
    return r
