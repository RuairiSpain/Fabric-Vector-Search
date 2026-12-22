"""Keyword side of hybrid search: one tokenizer and BM25 everywhere.

The same `tokenize` runs in the notebook, on Spark executors (Lakehouse keyword index)
and decides the terms sent to KQL (Eventhouse), so a query matches the same way on
every store. It is deliberately simple (Unicode words, lower case, optional English
stop words, no stemming): enough for names, codes, product numbers and rare words,
which is exactly what vectors miss and what hybrid search is for.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

_WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)

ENGLISH_STOP_WORDS = frozenset("""
a an and are as at be but by for from has have in into is it its of on or that the their this to was were
will with what when where which who why how do does did not no so than then there these those i you he she we
they them our your my me us
""".split())


def tokenize(text: Optional[str], stop_words: Optional[frozenset] = ENGLISH_STOP_WORDS,
             min_len: int = 1, max_len: int = 64) -> List[str]:
    if not text:
        return []
    toks = [t.lower() for t in _WORD.findall(str(text))]
    return [t for t in toks if min_len <= len(t) <= max_len and not (stop_words and t in stop_words)]


def query_terms(text: Optional[str], stop_words=ENGLISH_STOP_WORDS, max_terms: int = 32) -> List[str]:
    """Distinct query terms, first occurrence order, capped (protects KQL / SQL size)."""
    seen, out = set(), []
    for t in tokenize(text, stop_words):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:max_terms]


@dataclass
class BM25Params:
    k1: float = 1.2      # same defaults as Azure AI Search BM25Similarity
    b: float = 0.75


def bm25_idf(n_docs: int, df: int) -> float:
    """Lucene / AI Search idf: ln(1 + (N - df + 0.5) / (df + 0.5)). Always > 0."""
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def bm25_term(tf: float, idf: float, doc_len: float, avg_len: float, p: BM25Params) -> float:
    if tf <= 0:
        return 0.0
    norm = p.k1 * (1.0 - p.b + p.b * (doc_len / max(avg_len, 1e-9)))
    return idf * tf * (p.k1 + 1.0) / (tf + norm)


@dataclass
class BM25Index:
    """In-memory inverted index (MemoryBackend, tests, and the reference for Spark / KQL)."""
    params: BM25Params = field(default_factory=BM25Params)
    stop_words: Optional[frozenset] = ENGLISH_STOP_WORDS
    postings: Dict[str, Dict[int, int]] = field(default_factory=dict)
    doc_len: List[int] = field(default_factory=list)

    @classmethod
    def build(cls, texts: Iterable[Optional[str]], params: Optional[BM25Params] = None,
              stop_words=ENGLISH_STOP_WORDS) -> "BM25Index":
        idx = cls(params or BM25Params(), stop_words)
        for row, text in enumerate(texts):
            toks = tokenize(text, stop_words)
            idx.doc_len.append(len(toks))
            for t, c in Counter(toks).items():
                idx.postings.setdefault(t, {})[row] = c
        return idx

    @property
    def n_docs(self) -> int:
        return len(self.doc_len)

    @property
    def avg_len(self) -> float:
        return float(np.mean(self.doc_len)) if self.doc_len else 0.0

    def score(self, terms: Sequence[str], allowed: Optional[np.ndarray] = None) -> Dict[int, float]:
        """row -> BM25 score for rows matching at least one term. `allowed` is a boolean row mask."""
        out: Dict[int, float] = {}
        n, avg = self.n_docs, self.avg_len
        for t in terms:
            post = self.postings.get(t)
            if not post:
                continue
            idf = bm25_idf(n, len(post))
            for row, tf in post.items():
                if allowed is not None and not allowed[row]:
                    continue
                out[row] = out.get(row, 0.0) + bm25_term(tf, idf, self.doc_len[row], avg, self.params)
        return out
