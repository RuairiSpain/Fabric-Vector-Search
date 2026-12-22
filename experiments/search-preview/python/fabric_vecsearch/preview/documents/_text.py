"""Query-side text helpers with no NumPy dependency (kept identical to preview.text;
a test asserts both tokenizers agree)."""
from __future__ import annotations

import re
from typing import List, Optional

_WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
KQL_WORD_REGEX = r"[\p{L}\p{N}]+(?:[-'][\p{L}\p{N}]+)*"

ENGLISH_STOP_WORDS = frozenset("""
a an and are as at be but by for from has have in into is it its of on or that the their this to was were
will with what when where which who why how do does did not no so than then there these those i you he she we
they them our your my me us
""".split())


def tokenize_with_offsets(text: Optional[str], stop_words=ENGLISH_STOP_WORDS):
    out = []
    for m in _WORD.finditer(text or ""):
        t = m.group(0).lower()
        if 1 <= len(t) <= 64 and not (stop_words and t in stop_words):
            out.append((t, m.start(), m.end()))
    return out


def query_terms(text: Optional[str], max_terms: int = 32) -> List[str]:
    seen, out = set(), []
    for t, _, _ in tokenize_with_offsets(text):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:max_terms]
