"""Runs the skills of a DataSource over a batch of source records.

A record is a flat dict. Each skill reads some of its columns and adds others; a SplitSkill turns one
record into one record per chunk, and the skills after it run on every chunk."""
from __future__ import annotations

import math
import re
import struct
from copy import deepcopy
from numbers import Real
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .._destinations import custom_headers, skill_destinations, skill_target
from ..exceptions import HttpResponseError
from ..indexes.models import AzureOpenAIEmbeddingSkill, PythonSkill, SplitSkill, WebApiSkill
from .embedding_cache import fingerprint

EMBEDDING_BATCH = 64
EMBEDDING_BATCH_CHARS = 400_000


def split_text(text: str, mode: str, max_len: int, overlap: int, max_pages: int, unit: str) -> List[str]:
    if not text:
        return []
    f = 4 if unit == "tokens" else 1
    max_len, overlap = max_len * f, overlap * f
    sents = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", text) if s.strip()]
    if mode == "sentences":
        return sents[:max_pages] if max_pages else sents
    pages, cur = [], ""
    for s in sents:
        while len(s) > max_len:                         # hard-split very long sentences
            if cur:
                pages.append(cur); cur = ""
            pages.append(s[:max_len]); s = s[max_len:]
        if cur and len(cur) + 1 + len(s) > max_len:
            pages.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail + " " + s).strip() if tail else s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        pages.append(cur)
    return pages[:max_pages] if max_pages else pages


class SkillRunner:
    """embedder: fn(texts, skill) -> vectors, in place of Azure OpenAI.
    functions: the PythonSkill objects given to build_index(), by name."""

    def __init__(self, http, cred, skills: Sequence[Any], *, functions: Sequence[PythonSkill] = (),
                 embedder: Optional[Callable[[List[str], Any], List[List[float]]]] = None, cache=None,
                 read_cache: bool = True, allowed_destinations=None):
        self.http, self.cred, self.embedder, self.cache = http, cred, embedder, cache
        self.destinations = skill_destinations(allowed_destinations)
        given = {f.name: f for f in functions}
        self.skills = [given.pop(s.name, s) if isinstance(s, PythonSkill) else s for s in skills]
        if given:
            raise ValueError(f"the data source of the index has no Python skill named {sorted(given)}")
        for s in self.skills:
            if isinstance(s, PythonSkill) and s.__dict__.get("_function") is None:
                raise ValueError(f"build_index() needs the Python function of skill {s.name!r}: skills=[{s.name}]")
            if not isinstance(s, (SplitSkill, AzureOpenAIEmbeddingSkill, WebApiSkill, PythonSkill)):
                raise ValueError(f"unsupported skill {type(s).__name__}")
            if isinstance(s, WebApiSkill):
                skill_target(s.url, s.resource_id, self.destinations)
        # A stored vector can turn out to be unusable, and then its record runs again without the cache.
        # Your own functions and endpoints should not run twice for that, so they turn cache reads off.
        self.read_cache = read_cache and not any(isinstance(s, (WebApiSkill, PythonSkill)) for s in self.skills)
        self.embeddings_created = self.embeddings_reused = 0

    def run(self, records: List[dict], *, use_cache: bool = True) -> List[Tuple[List[dict], Dict[str, list], Set[str]]]:
        """For each record: (its output records, new embeddings by fingerprint, fingerprints reused)."""
        rows: List[List[dict]] = [[dict(r)] for r in records]
        created: List[Dict[str, list]] = [{} for _ in records]
        reused: List[Set[str]] = [set() for _ in records]
        for sk in self.skills:
            if isinstance(sk, SplitSkill):
                rows = [[dict(r, **{sk.target: t}) for r in out
                         for t in split_text(_text(r.get(sk.source)), sk.mode, sk.max_length, sk.overlap,
                                             int(sk.max_chunks or 0), sk.unit)] for out in rows]
                continue
            flat = [(i, r) for i, out in enumerate(rows) for r in out]
            if not flat:
                continue
            if isinstance(sk, AzureOpenAIEmbeddingSkill):
                vectors, prints, hits = self._embed(sk, [_text(r.get(sk.source)) for _, r in flat],
                                                    use_cache and self.read_cache)
                for pos, ((i, r), v) in enumerate(zip(flat, vectors)):
                    r[sk.target] = v
                    if pos in prints:
                        if pos in hits:
                            reused[i].add(prints[pos])
                        else:
                            created[i][prints[pos]] = v
            else:
                call = self._web_api if isinstance(sk, WebApiSkill) else self._python
                for (_, r), res in zip(flat, call(sk, [r for _, r in flat])):
                    missing = [o for o in sk.outputs if o not in res]
                    if missing:
                        raise ValueError(f"skill {sk.name or sk.url!r} did not return {missing}")
                    r.update({o: res[o] for o in sk.outputs})
        return list(zip(rows, created, reused))

    @staticmethod
    def _python(sk, records):
        out = []
        for r in records:
            res = sk(deepcopy(r))
            if not isinstance(res, dict):
                raise ValueError(f"skill {sk.name!r} must return a dict")
            out.append(res)
        return out

    def _web_api(self, sk, records):
        from ..identity import auth_headers
        scope = skill_target(sk.url, sk.resource_id, self.destinations)
        h = custom_headers(sk.http_headers, has_token=scope is not None)
        if scope:
            if not callable(getattr(self.cred, "token", None)):
                raise ValueError("a web API skill with resource_id needs a token credential")
            h.update(auth_headers(self.cred, scope))
        out: List[dict] = []
        for b in range(0, len(records), sk.batch_size):
            vals = [{"recordId": str(b + j), "data": {n: r.get(n) for n in sk.inputs}}
                    for j, r in enumerate(records[b:b + sk.batch_size])]
            res = self.http.send("POST", sk.url, h, json_body={"values": vals}).json()
            for v in _response_records(res, "values", "recordId", [x["recordId"] for x in vals]):
                if v.get("errors"):
                    raise HttpResponseError("web API skill returned a record error")
                if not isinstance(v.get("data"), dict):
                    raise ValueError("web API skill record is missing its data object")
                out.append(v["data"])
        return out

    def _embed(self, sk, texts: List[str], read_cache: bool):
        """(vectors, fingerprint by position, positions whose vector was stored)."""
        vectors: List[Optional[List[float]]] = [None] * len(texts)
        todo = [i for i, t in enumerate(texts) if t.strip()]
        prints: Dict[int, str] = {}
        hits: Set[int] = set()
        if self.cache is not None:
            prints = {i: fingerprint(sk, texts[i]) for i in todo}
            if read_cache and todo:
                stored = self.cache.get_many(prints.values())
                for i in todo:
                    if prints[i] in stored:
                        try:
                            vectors[i] = _valid_vector(stored[prints[i]], sk.dimensions)
                        except (TypeError, ValueError, OverflowError):
                            continue                    # an unusable stored vector counts as a miss
                        hits.add(i)
        self.embeddings_reused += len(hits)
        first: Dict[str, int] = {}                      # equal chunks are embedded once
        for i in todo:
            if i not in hits:
                first.setdefault(texts[i], i)
        dim = sk.dimensions
        for idxs in _embedding_batches(list(first.values()), texts):
            for i, v in zip(idxs, self._embeddings(sk, [texts[i] for i in idxs])):
                vectors[i] = _valid_vector(v, dim)
                dim = len(vectors[i])
            self.embeddings_created += len(idxs)
        for i in todo:
            if vectors[i] is None:
                vectors[i] = vectors[first[texts[i]]]
        return vectors, prints, hits

    def _embeddings(self, sk, batch: List[str]) -> List[Any]:
        if self.embedder is not None:
            out = list(self.embedder(batch, sk))
        else:
            from ..identity import cognitive_headers
            url = (f"{sk.endpoint.rstrip('/')}/openai/deployments/{sk.deployment}/embeddings"
                   f"?api-version={sk.api_version}")
            body: Dict[str, Any] = {"input": batch}
            if sk.dimensions:
                body["dimensions"] = int(sk.dimensions)
            res = self.http.send("POST", url, cognitive_headers(self.cred, url), json_body=body).json()
            out = [d["embedding"] for d in _response_records(res, "data", "index", list(range(len(batch))))]
        if len(out) != len(batch):
            raise ValueError("embedding response count does not match its inputs")
        return out


def _text(value) -> str:
    return "" if value is None else value if isinstance(value, str) else str(value)


def _embedding_batches(positions, texts):
    batch, size = [], 0
    for i in positions:
        if batch and (len(batch) >= EMBEDDING_BATCH or size + len(texts[i]) > EMBEDDING_BATCH_CHARS):
            yield batch
            batch, size = [], 0
        batch.append(i)
        size += len(texts[i])
    if batch:
        yield batch


def _valid_vector(vector, dimensions) -> List[float]:
    if isinstance(vector, (str, bytes, dict)):
        raise ValueError("embedding response must contain numeric vectors")
    values = list(vector)
    if (not values or (dimensions and len(values) != int(dimensions)) or
            any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x) for x in values)):
        raise ValueError("embedding response contains an invalid vector")
    _float32_vector(values)
    return [float(x) for x in values]


def _response_records(response, collection, id_field, expected):
    records = response.get(collection) if isinstance(response, dict) else None
    if not isinstance(records, list) or len(records) != len(expected):
        raise ValueError("skill response count does not match its inputs")
    ids, found = set(expected), {}
    for record in records:
        identity = record.get(id_field) if isinstance(record, dict) else None
        if type(identity) is not type(expected[0]) or identity not in ids or identity in found:
            raise ValueError("skill response has a duplicate, unknown, or malformed record ID")
        found[identity] = record
    return [found[i] for i in expected]


def _float32_vector(values):
    try:
        return struct.pack(f"={len(values)}f", *values)
    except (OverflowError, struct.error):
        raise ValueError("vector contains values outside float32") from None
