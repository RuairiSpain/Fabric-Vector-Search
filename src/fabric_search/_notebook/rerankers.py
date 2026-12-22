"""Second-stage rerankers, the counterpart of AI Search's semantic ranker.

A reranker reads the query text and the text of the top N fused results (N=50 by
default, the same window AI Search uses) and returns a relevance score per result.
The client then re-orders those N results by that score and adds a
`reranker_score` column. Results beyond the window keep their order behind them.

Scores: the built-in LLM reranker returns 0-4 like AI Search's @search.rerankerScore
(4 = highly relevant), so `min_reranker_score` thresholds transfer between the two.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Callable, List, Optional, Sequence

import numpy as np


class Reranker:
    name: str = "reranker"

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class CallableReranker(Reranker):
    """Wrap fn(query, documents) -> scores."""

    def __init__(self, fn: Callable[[str, List[str]], Sequence[float]], name: str = "callable"):
        self.fn, self.name = fn, name

    def score(self, query, documents):
        s = np.asarray(self.fn(query, list(documents)), dtype="float64")
        if s.shape != (len(documents),):
            raise ValueError(f"reranker returned {s.shape}, expected ({len(documents)},)")
        return s


class CrossEncoderReranker(Reranker):
    """Local cross-encoder (sentence-transformers), e.g. 'cross-encoder/ms-marco-MiniLM-L-6-v2'.
    Runs on the notebook driver; ~50 pairs take tens of milliseconds on CPU for MiniLM-class models."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", max_length: int = 512,
                 batch_size: int = 32):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("pip install sentence-transformers to use CrossEncoderReranker") from e
        self.model = CrossEncoder(model_name, max_length=max_length)
        self.batch_size = batch_size
        self.name = f"cross-encoder:{model_name}"

    def score(self, query, documents):  # pragma: no cover - needs the model
        return np.asarray(self.model.predict([(query, d or "") for d in documents],
                                             batch_size=self.batch_size), dtype="float64")


_PROMPT = """You grade search results for relevance to a query.
Score each numbered passage from 0 to 4:
4 = fully answers the query, 3 = mostly relevant, 2 = partly relevant, 1 = barely related, 0 = irrelevant.
Reply with JSON only: {{"scores": [s1, s2, ...]}} with exactly {n} numbers in passage order.

Query: {query}

Passages:
{passages}"""


class AzureOpenAIChatReranker(Reranker):
    """LLM-as-reranker on an Azure OpenAI / Foundry chat deployment, scores 0-4.

    Cost and latency: one chat call per query (all passages in one prompt). Passages are
    truncated to `max_chars` each. Use a small, fast model (e.g. a mini deployment).
    """

    def __init__(self, endpoint: str, deployment: str, api_version: str = "2024-10-21",
                 token_provider: Optional[Callable[[], str]] = None, api_key: Optional[str] = None,
                 max_chars: int = 1200, timeout: float = 60.0, max_retries: int = 4):
        if not (token_provider or api_key):
            raise ValueError("pass token_provider (Entra ID) or api_key")
        self.endpoint, self.deployment, self.api_version = endpoint.rstrip("/"), deployment, api_version
        self.token_provider, self.api_key = token_provider, api_key
        self.max_chars, self.timeout, self.max_retries = max_chars, timeout, max_retries
        self.name = f"aoai-chat:{deployment}"

    def build_prompt(self, query: str, documents: Sequence[str]) -> str:
        passages = "\n".join(f"[{i + 1}] {(d or '')[:self.max_chars]}" for i, d in enumerate(documents))
        return _PROMPT.format(n=len(documents), query=query, passages=passages)

    @staticmethod
    def parse_scores(content: str, n: int) -> np.ndarray:
        m = re.search(r"\{.*\}", content, re.S)
        scores = json.loads(m.group(0) if m else content)["scores"]
        s = np.clip(np.asarray([float(x) for x in scores][:n], dtype="float64"), 0, 4)
        if len(s) < n:                       # model dropped some: treat missing as irrelevant
            s = np.concatenate([s, np.zeros(n - len(s))])
        return s

    def score(self, query, documents):  # pragma: no cover - network
        url = (f"{self.endpoint}/openai/deployments/{self.deployment}/chat/completions"
               f"?api-version={self.api_version}")
        body = {"messages": [{"role": "user", "content": self.build_prompt(query, documents)}],
                "temperature": 0, "response_format": {"type": "json_object"}}
        headers = {"Content-Type": "application/json"}
        if self.token_provider:
            headers["Authorization"] = f"Bearer {self.token_provider()}"
        else:
            headers["api-key"] = self.api_key
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    content = json.loads(r.read())["choices"][0]["message"]["content"]
                return self.parse_scores(content, len(documents))
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                raise RuntimeError(f"rerank call failed: HTTP {e.code}") from None
        raise RuntimeError("rerank call failed after retries")
