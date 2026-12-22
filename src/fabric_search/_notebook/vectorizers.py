"""Query vectorizers: turn the user's text into the query vector, like AI Search's
integrated vectorization at query time.

The index must be searched with the SAME embedding model that produced the stored
vectors. A `VectorizerSpec` (provider, model, dimensions) is saved in the search
profile next to the index and checked on every query, so a model change fails loudly
instead of silently returning nonsense neighbours.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from .text import tokenize


class VectorizerError(RuntimeError):
    pass


@dataclass
class VectorizerSpec:
    kind: str                         # "azure_openai" | "callable" | "hashing" | ...
    model: str                        # model / deployment that produced the stored vectors
    dimensions: int
    endpoint: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


class Vectorizer:
    spec: VectorizerSpec

    def embed(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def check_compatible(spec: Optional[VectorizerSpec], profile_spec: Optional[VectorizerSpec],
                     index_dim: Optional[int]) -> None:
    """Fail before searching if the query model cannot match the indexed vectors."""
    if spec is None:
        return
    if index_dim is not None and spec.dimensions != index_dim:
        raise VectorizerError(f"vectorizer returns {spec.dimensions}-d vectors but the index is {index_dim}-d")
    if profile_spec is not None and (spec.model, spec.dimensions) != (profile_spec.model, profile_spec.dimensions):
        raise VectorizerError(
            f"vectorizer model {spec.model!r}/{spec.dimensions}d differs from the model saved with the index "
            f"({profile_spec.model!r}/{profile_spec.dimensions}d). Re-embed and re-index, or use the saved model.")


class CallableVectorizer(Vectorizer):
    """Wrap any function list[str] -> array (n, d): Fabric AI functions, SynapseML, a local model, ..."""

    def __init__(self, fn: Callable[[List[str]], object], model: str, dimensions: int, kind: str = "callable"):
        self.fn = fn
        self.spec = VectorizerSpec(kind=kind, model=model, dimensions=int(dimensions))

    def embed(self, texts):
        x = np.asarray(self.fn(list(texts)), dtype="float32")
        if x.ndim != 2 or x.shape[1] != self.spec.dimensions:
            raise VectorizerError(f"function returned shape {x.shape}, expected (n, {self.spec.dimensions})")
        return x


class HashingVectorizer(Vectorizer):
    """Deterministic bag-of-words hashing. NOT semantic: for tests, demos and smoke checks only."""

    def __init__(self, dimensions: int = 64, model: str = "hashing-v1"):
        self.spec = VectorizerSpec(kind="hashing", model=model, dimensions=int(dimensions))

    def embed(self, texts):
        d = self.spec.dimensions
        out = np.zeros((len(texts), d), dtype="float32")
        for i, t in enumerate(texts):
            for tok in tokenize(t, stop_words=None):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
                out[i, h % d] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return out / n


def fabric_token_provider(audience: str = "https://cognitiveservices.azure.com") -> Callable[[], str]:
    """Entra token from the Fabric notebook identity (no secrets in code)."""
    def get():
        try:
            import notebookutils
            return notebookutils.credentials.getToken(audience)
        except Exception:
            from notebookutils import mssparkutils
            return mssparkutils.credentials.getToken(audience)
    return get


class AzureOpenAIVectorizer(Vectorizer):
    """Azure OpenAI / Foundry embeddings deployment (REST, no SDK dependency).

    Auth: pass `token_provider` (recommended: Entra ID, e.g. fabric_token_provider()) or `api_key`
    (read it from Key Vault with notebookutils.credentials.getSecret, never hard-code it).
    `dimensions` is sent for text-embedding-3-* models so shortened (MRL) embeddings match the index.
    """

    def __init__(self, endpoint: str, deployment: str, dimensions: int, api_version: str = "2024-10-21",
                 token_provider: Optional[Callable[[], str]] = None, api_key: Optional[str] = None,
                 send_dimensions: bool = True, batch_size: int = 64, max_retries: int = 5, timeout: float = 30.0,
                 model: Optional[str] = None):
        if not (token_provider or api_key):
            raise VectorizerError("pass token_provider (Entra ID) or api_key")
        self.endpoint = endpoint.rstrip("/")
        self.deployment = deployment
        self.api_version = api_version
        self.token_provider, self.api_key = token_provider, api_key
        self.send_dimensions = send_dimensions
        self.batch_size, self.max_retries, self.timeout = batch_size, max_retries, timeout
        self.spec = VectorizerSpec(kind="azure_openai", model=model or deployment, dimensions=int(dimensions),
                                   endpoint=self.endpoint, extra={"api_version": api_version})

    def _post(self, body: dict) -> dict:
        url = f"{self.endpoint}/openai/deployments/{self.deployment}/embeddings?api-version={self.api_version}"
        headers = {"Content-Type": "application/json"}
        if self.token_provider:
            headers["Authorization"] = f"Bearer {self.token_provider()}"
        else:
            headers["api-key"] = self.api_key
        data = json.dumps(body).encode()
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    ra = e.headers.get("retry-after") if e.headers else None
                    time.sleep(float(ra) if ra and ra.replace(".", "", 1).isdigit() else delay)
                    delay = min(delay * 2, 30)
                    continue
                raise VectorizerError(f"embedding call failed: HTTP {e.code}") from None
            except urllib.error.URLError as e:
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                raise VectorizerError(f"embedding endpoint unreachable: {e.reason}") from None
        raise VectorizerError("embedding call failed after retries")

    def embed(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            body = {"input": list(texts[i:i + self.batch_size])}
            if self.send_dimensions:
                body["dimensions"] = self.spec.dimensions
            res = self._post(body)
            rows = sorted(res["data"], key=lambda r: r["index"])
            out.extend(r["embedding"] for r in rows)
        x = np.asarray(out, dtype="float32")
        if x.shape[1] != self.spec.dimensions:
            raise VectorizerError(f"endpoint returned {x.shape[1]}-d vectors, expected {self.spec.dimensions}")
        return x
