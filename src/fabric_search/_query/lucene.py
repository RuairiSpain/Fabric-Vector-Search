"""Full-text query language (tier 2): AI Search `simple` and `full` (Lucene) syntax.

simple   +term (AND)  |  (OR)  -term (NOT)  "phrase"  prefix*  ( )  \\ escapes
full     field:term  field:(a b)  AND OR NOT && || !  +/-  "phrase"~slop  term~[0-2] (fuzzy)
         term^2 (boost)  te?t / te*t (wildcard)  /regex/  ( )

The parsed tree is compiled per index into
  * a KQL boolean predicate (which rows match), using `has`, `has_prefix` and RE2 regexes,
    against the field columns or the hidden analyzed columns written at upload time;
  * a Python matcher with the same semantics (LocalEngine, search.ismatch in filters);
  * BM25 scoring terms with boosts, and prefixes (constant-score, like Lucene).
Query terms are analyzed with each field's search analyzer, and expanded with the field's
synonym maps before compilation.

Deviation from AI Search, by design: in simple syntax with searchMode=any, `-term` excludes
the term (AI Search reads `a -b` as `a OR NOT b`, which matches almost every document).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .analysis import (Analyzer, Synonyms, build_analyzer, field_analyzers, hidden_text_column, leaf_text_fields,
                       needs_hidden_column, values_at)
from .text import KQL_WORD_REGEX


class QuerySyntaxError(ValueError):
    pass


# =========================================================================== tree
@dataclass
class Term:
    text: str
    field: Optional[str] = None
    kind: str = "term"            # term | prefix | wildcard | fuzzy | regex
    fuzz: int = 0
    boost: float = 1.0


@dataclass
class Phrase:
    words: List[str]
    field: Optional[str] = None
    slop: int = 0
    boost: float = 1.0


@dataclass
class Bool:
    must: List = dc_field(default_factory=list)
    should: List = dc_field(default_factory=list)
    must_not: List = dc_field(default_factory=list)
    boost: float = 1.0

    def empty(self):
        return not (self.must or self.should or self.must_not)


# =========================================================================== lexer / parser
_FULL = re.compile(r"""
   (?P<ws>\s+)
 | (?P<phrase>"(?:[^"\\]|\\.)*"(?:~\d+)?(?:\^\d+(?:\.\d+)?)?)
 | (?P<regex>/(?:[^/\\]|\\.)+/(?:\^\d+(?:\.\d+)?)?)
 | (?P<and>&&|AND\b)
 | (?P<or>\|\||OR\b)
 | (?P<not>!|NOT\b)
 | (?P<plus>\+) | (?P<minus>-(?=\S))
 | (?P<lp>\() | (?P<rp>\)(?:\^\d+(?:\.\d+)?)?)
 | (?P<field>[A-Za-z_][A-Za-z0-9_/]*:(?=\S))
 | (?P<word>(?:\\.|[^\s()"+!:\\^~])(?:\\.|[^\s()"!:\\^~])*(?:~\d?(?:\.\d+)?)?(?:\^\d+(?:\.\d+)?)?)
""", re.VERBOSE)

_SIMPLE = re.compile(r"""
   (?P<ws>\s+)
 | (?P<phrase>"(?:[^"\\]|\\.)*")
 | (?P<plus>\+) | (?P<or>\|) | (?P<minus>-(?=\S))
 | (?P<lp>\() | (?P<rp>\))
 | (?P<word>(?:\\.|[^\s()"+|\\])(?:\\.|[^\s()"|\\])*)
""", re.VERBOSE)


def _boost(tok: str) -> Tuple[str, float]:
    m = re.search(r"\^(\d+(?:\.\d+)?)$", tok)
    return (tok[:m.start()], float(m.group(1))) if m else (tok, 1.0)


def _unescape(s: str) -> str:
    return re.sub(r"\\(.)", r"\1", s)


class _Parser:
    def __init__(self, text: str, syntax: str, mode: str):
        rx = _FULL if syntax == "full" else _SIMPLE
        self.toks, pos = [], 0
        while pos < len(text):
            m = rx.match(text, pos)
            if not m:
                raise QuerySyntaxError(f"cannot parse the query near {text[pos:pos + 15]!r}")
            pos = m.end()
            if m.lastgroup != "ws":
                self.toks.append((m.lastgroup, m.group(0)))
        self.toks.append(("eof", ""))
        self.i, self.syntax, self.mode = 0, syntax, mode

    def peek(self):
        return self.toks[self.i]

    def take(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def parse(self) -> Bool:
        b = self.clauses(None)
        if self.peek()[0] != "eof":
            raise QuerySyntaxError(f"unexpected {self.peek()[1]!r}")
        return b

    def clauses(self, fld: Optional[str]) -> Bool:
        """A run of clauses with Lucene occur logic; AND/OR between clauses adjust it."""
        items: List[Tuple[str, object]] = []     # (occur, node) occur in must/should/must_not/default
        pending_conj = None
        while self.peek()[0] not in ("eof", "rp"):
            k, v = self.peek()
            if k == "and":
                self.take(); pending_conj = "and"
                if items and items[-1][0] == "default":
                    items[-1] = ("must", items[-1][1])
                continue
            if k == "or":
                self.take(); pending_conj = "or"
                if self.syntax == "simple" and items and items[-1][0] == "default":
                    items[-1] = ("should", items[-1][1])
                continue
            occur = "default"
            if k in ("plus",):
                self.take(); occur = "must"
            elif k in ("minus", "not"):
                self.take(); occur = "must_not"
            node = self.atom(fld)
            if node is None:
                continue
            if occur == "default":
                if pending_conj == "and":
                    occur = "must"
                elif pending_conj == "or":
                    occur = "should"
            elif occur == "must" and self.syntax == "simple":
                # simple syntax: + is AND between the neighbours
                if items and items[-1][0] == "default":
                    items[-1] = ("must", items[-1][1])
            items.append((occur, node))
            pending_conj = None
        b = Bool()
        for occur, node in items:
            if occur == "default":
                occur = "must" if self.mode == "all" else "should"
            getattr(b, occur).append(node)
        return b

    def atom(self, fld: Optional[str]):
        k, v = self.take()
        if k == "field":
            f = v[:-1]
            if self.peek()[0] == "lp":
                self.take()
                inner = self.clauses(f)
                _, rp = self.take()
                inner.boost = _boost(rp)[1] if rp.startswith(")") else 1.0
                return inner
            return self.atom(f)
        if k == "lp":
            inner = self.clauses(fld)
            if self.peek()[0] != "rp":
                raise QuerySyntaxError("missing )")
            _, rp = self.take()
            inner.boost = _boost(rp)[1]
            return inner
        if k == "phrase":
            body, boost = _boost(v)
            m = re.match(r'^"(.*)"(?:~(\d+))?$', body, re.S)
            words = _unescape(m.group(1)).split()
            if not words:
                return None
            return Phrase(words, fld, int(m.group(2) or 0), boost)
        if k == "regex":
            body, boost = _boost(v)
            return Term(body[1:-1], fld, "regex", 0, boost)
        if k == "word":
            body, boost = _boost(v)
            fz = re.search(r"~(\d?)(?:\.\d+)?$", body) if self.syntax == "full" else None
            if fz and not body.endswith("\\~"):
                body = body[:fz.start()]
                return Term(_unescape(body), fld, "fuzzy", int(fz.group(1) or 2), boost)
            if self.syntax == "simple" and body.endswith("*") and not body.endswith("\\*"):
                return Term(_unescape(body[:-1]), fld, "prefix", 0, boost)
            if self.syntax == "full" and re.search(r"(?<!\\)[*?]", body):
                if re.fullmatch(r"[^*?]+\*", body):
                    return Term(_unescape(body[:-1]), fld, "prefix", 0, boost)
                return Term(body, fld, "wildcard", 0, boost)
            return Term(_unescape(body), fld, "term", 0, boost)
        raise QuerySyntaxError(f"unexpected {v!r}")


def parse_query(text: str, syntax: str = "simple", mode: str = "any") -> Bool:
    if syntax not in ("simple", "full"):
        raise ValueError("query syntax must be simple or full")
    return _Parser(text or "", syntax, mode).parse()


# =========================================================================== compile
@dataclass
class TextField:
    path: str                      # "content", "address/city"
    has_col: str                   # KQL expression for has / has_prefix / matches regex
    tokens_kql: str                # KQL expression -> dynamic array of tokens (BM25)
    hidden_column: Optional[str]   # physical analyzed column, if used
    analyzer: Analyzer             # query-time analyzer
    index_analyzer: Analyzer
    synonyms: Optional[Synonyms] = None

    @property
    def hidden(self) -> bool:
        return self.hidden_column is not None


def _q(name: str) -> str:
    from .._engines.kql import q
    return q(name)


def _s(v: str) -> str:
    from .._engines.kql import s
    return s(v)


def text_fields(index, names: Sequence[str], synonym_maps: Optional[Dict[str, Synonyms]] = None) -> List[TextField]:
    leaves = {p: (f, inside) for p, f, inside in leaf_text_fields(index)}
    out = []
    for n in names:
        if n not in leaves:
            raise ValueError(f"field {n!r} is not searchable")
        f, inside = leaves[n]
        ia, qa = field_analyzers(index, f)
        syn = None
        for sm in (f.synonym_map_names or []):
            s = (synonym_maps or {}).get(sm)
            if s is None:
                if synonym_maps is not None:
                    raise ValueError(f"field {n} uses synonym map {sm!r}, which does not exist")
                continue                     # index-time analysis: synonyms only apply to queries
            syn = s if syn is None else _merge_syn(syn, s)
        if needs_hidden_column(f, inside):
            hidden = hidden_text_column(n)
            col = _q(hidden)
            out.append(TextField(n, col, f'split({col}, " ")', hidden, qa, ia, syn))
        else:
            col = _q(n)
            expr = col if "Collection" not in f.type else f"tostring({col})"
            out.append(TextField(n, expr, f'extract_all(@"({KQL_WORD_REGEX})", tolower(tostring({col})))', None,
                                 qa, ia, syn))
    return out


def _merge_syn(a: Synonyms, b: Synonyms) -> Synonyms:
    c = Synonyms([])
    for src in (a, b):
        for k, v in src.equiv.items():
            c.equiv.setdefault(k, []).extend(v)
        for k, v in src.explicit.items():
            c.explicit.setdefault(k, []).extend(v)
    c.max_len = max(a.max_len, b.max_len)
    return c


def _rx_escape(s: str) -> str:
    return re.sub(r"([.\\+*?\[^\]$(){}=!<>|:\-#/])", r"\\\1", s)


def _wild_to_rx(w: str, cls: str = "[^ ]") -> str:
    out = []
    i = 0
    while i < len(w):
        c = w[i]
        if c == "\\" and i + 1 < len(w):
            out.append(_rx_escape(w[i + 1])); i += 2; continue
        out.append(cls + "*" if c == "*" else cls if c == "?" else _rx_escape(c.lower()))
        i += 1
    return "".join(out)


def _fuzzy_rx(w: str, cls: str = "[^ ]") -> str:
    """Words within Damerau-Levenshtein distance 1 of w, as one RE2 alternation."""
    e = [_rx_escape(c) for c in w]
    alts = {"".join(e)}
    for i in range(len(w)):
        alts.add("".join(e[:i]) + cls + "".join(e[i + 1:]))                  # substitution
        alts.add("".join(e[:i]) + "".join(e[i + 1:]))                        # deletion
        if i + 1 < len(w):
            alts.add("".join(e[:i]) + e[i + 1] + e[i] + "".join(e[i + 2:]))   # transposition
    for i in range(len(w) + 1):
        alts.add("".join(e[:i]) + cls + "".join(e[i:]))                      # insertion
    return "(?:" + "|".join(sorted(a for a in alts if a)) + ")"


def damerau(a: str, b: str, cap: int = 3) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


class TextQuery:
    """A parsed query bound to the fields it searches."""

    def __init__(self, tree: Bool, fields: List[TextField], all_fields: List[TextField]):
        self.tree, self.fields = tree, fields
        self.by_path = {f.path: f for f in all_fields}
        self.scoring: Dict[str, float] = {}     # analyzed token -> boost (BM25)
        self.prefixes: List[str] = []           # constant-score prefixes
        self.highlight_terms: set = set()
        self._expand_synonyms(self.tree)
        self._collect(self.tree, 1.0, False)

    # ------------------------------------------------------------------ helpers
    def _targets(self, node) -> List[TextField]:
        f = getattr(node, "field", None)
        if f is None:
            return self.fields
        if f not in self.by_path:
            raise ValueError(f"field {f!r} in the query is not searchable")
        return [self.by_path[f]]

    def _expand_synonyms(self, b: Bool):
        if not any(f.synonyms for f in self.fields):
            for x in b.must + b.should + b.must_not:
                if isinstance(x, Bool):
                    self._expand_synonyms(x)
            return
        syn = next(f.synonyms for f in self.fields if f.synonyms)
        an = self.fields[0].analyzer
        for occur in ("must", "should"):
            lst, out, i = getattr(b, occur), [], 0
            while i < len(lst):
                x = lst[i]
                if isinstance(x, Bool):
                    self._expand_synonyms(x); out.append(x); i += 1; continue
                run = []
                j = i
                while j < len(lst) and isinstance(lst[j], Term) and lst[j].kind == "term" and lst[j].field is None:
                    run.append(lst[j]); j += 1
                if not run:
                    out.append(x); i += 1; continue
                k = 0
                while k < len(run):
                    hit = None
                    for n in range(min(syn.max_len, len(run) - k), 0, -1):
                        key = tuple(t for r in run[k:k + n] for t in an.terms(r.text))
                        if key and (key in syn.equiv or key in syn.explicit):
                            hit = (key, n)
                            break
                    if hit is None:
                        out.append(run[k]); k += 1; continue
                    key, n = hit
                    orig = run[k:k + n]
                    alts = syn.explicit.get(key) or []
                    group = Bool()
                    if key not in syn.explicit:
                        group.should.append(orig[0] if n == 1 else Phrase([r.text for r in orig]))
                        alts = syn.equiv.get(key, [])
                    for a in alts:
                        group.should.append(Term(a[0]) if len(a) == 1 else Phrase(list(a)))
                    out.append(group)
                    k += n
                i = j
            setattr(b, occur, out)

    def _collect(self, node, boost, negated):
        if isinstance(node, Bool):
            for x in node.must + node.should:
                self._collect(x, boost * node.boost, negated)
            for x in node.must_not:
                self._collect(x, boost, True)
            return
        if negated:
            return
        if isinstance(node, Phrase):
            for w in node.words:
                for f in self._targets(node):
                    for t in f.analyzer.terms(w):
                        self.scoring[t] = max(self.scoring.get(t, 0), boost * node.boost)
                        self.highlight_terms.add(t)
            return
        if node.kind == "term":
            for f in self._targets(node):
                for t in f.analyzer.terms(node.text):
                    self.scoring[t] = max(self.scoring.get(t, 0), boost * node.boost)
                    self.highlight_terms.add(t)
        elif node.kind == "prefix":
            p = node.text.lower()
            if p:
                self.prefixes.append(p)
        elif node.kind == "fuzzy":
            self.scoring[node.text.lower()] = max(self.scoring.get(node.text.lower(), 0), boost * node.boost)

    @property
    def is_empty(self) -> bool:
        return self.tree.empty()

    def has_predicate(self) -> bool:
        def exists(node):
            if isinstance(node, Bool):
                return any(exists(child) for group in (node.must, node.should, node.must_not) for child in group)
            targets = self._targets(node)
            if isinstance(node, Phrase):
                return any(f.analyzer.terms(word) for f in targets for word in node.words)
            if node.kind == "term":
                return any(f.analyzer.terms(node.text) for f in targets)
            return bool(targets) and (node.kind != "prefix" or bool(node.text))
        return exists(self.tree)

    def expanded_predicate_cost(self, clause_limit: int, term_limit: Optional[int] = None) -> Tuple[int, int]:
        """Count expanded clauses and, for filter-only text, distinct terms including negations."""
        count, terms, pending = 0, set(), [iter((self.tree,))]

        def charge(values):
            nonlocal count
            count += len(values)
            if term_limit is not None:
                terms.update(values)

        def within_budget():
            return count <= clause_limit and (term_limit is None or len(terms) <= term_limit)

        while pending and within_budget():
            node = next(pending[-1], None)
            if node is None:
                pending.pop()
                continue
            count += 1
            if isinstance(node, Bool):
                pending.extend(map(iter, (node.must, node.should, node.must_not)))
                continue
            for f in self._targets(node):
                count += 1
                if isinstance(node, Phrase):
                    for word in node.words:
                        charge(f.analyzer.terms(word))
                        if not within_budget():
                            break
                elif node.kind == "term":
                    toks = f.analyzer.terms(node.text)
                    charge(toks)
                    if len(toks) > 1:
                        for word in toks:
                            charge(f.analyzer.terms(word))
                            if not within_budget():
                                break
                else:
                    if term_limit is not None and node.text:
                        terms.add(node.text.lower())
                    if node.kind == "fuzzy" and node.fuzz:
                        count += 4 * len(node.text) + 2  # upper bound on _fuzzy_rx alternatives
                if not within_budget():
                    break
        return count, len(terms)

    # ------------------------------------------------------------------ KQL
    def kql(self) -> str:
        return self._kql(self.tree) or "true"

    def _kql(self, n) -> Optional[str]:
        if isinstance(n, Bool):
            must = [x for x in (self._kql(c) for c in n.must) if x]
            should = [x for x in (self._kql(c) for c in n.should) if x]
            nots = [x for x in (self._kql(c) for c in n.must_not) if x]
            parts = list(must)
            if should and not must:
                parts.append("(" + " or ".join(should) + ")")
            parts += [f"not({x})" for x in nots]
            if not parts:
                return None
            if not must and not should:
                parts.insert(0, "true")
            return "(" + " and ".join(parts) + ")"
        alts = []
        for f in self._targets(n):
            c = self._kql_field(n, f)
            if c:
                alts.append(c)
        return "(" + " or ".join(alts) + ")" if alts else None

    def _kql_field(self, n, f: TextField) -> Optional[str]:
        col = f.has_col
        sep = " " if f.hidden else r"\W+"
        if isinstance(n, Phrase):
            toks = [t for w in n.words for t in f.analyzer.terms(w)]
            if not toks:
                return None
            if len(toks) == 1:
                return f"{col} has {_s(toks[0])}"
            gap = sep if n.slop == 0 else f"(?:{sep}[^ ]+){{0,{int(n.slop)}}}{sep}" if f.hidden else \
                f"(?:\\W+\\w+){{0,{int(n.slop)}}}\\W+"
            rx = r"(?i)\b" + (gap if n.slop else sep).join(_rx_escape(t) for t in toks) + r"\b"
            pre = " and ".join(f"{col} has {_s(t)}" for t in toks)
            return f"({pre} and {col} matches regex {_s(rx)})"
        if n.kind == "term":
            toks = f.analyzer.terms(n.text)
            if not toks:
                return None
            if len(toks) == 1:
                return f"{col} has {_s(toks[0])}"
            return self._kql_field(Phrase(toks, n.field), f)
        if n.kind == "prefix":
            p = n.text.lower()
            return f"{col} has_prefix {_s(p)}" if p else None
        cls = "[^ ]" if f.hidden else "\\w"
        # built outside the f-strings: Python 3.10 and 3.11 allow no backslash inside {...}
        start, end = "(?i)(?:^|[^\\w])", "(?:$|[^\\w])"
        if n.kind == "wildcard":
            return f"{col} matches regex {_s(start + _wild_to_rx(n.text, cls) + end)}"
        if n.kind == "regex":
            return f"{col} matches regex {_s(start + '(?:' + n.text + ')' + end)}"
        if n.kind == "fuzzy":
            w = n.text.lower()
            if n.fuzz == 0:
                return f"{col} has {_s(w)}"
            return f"{col} matches regex {_s(start + _fuzzy_rx(w, cls) + end)}"
        return None

    # ------------------------------------------------------------------ Python
    def field_tokens(self, doc: dict) -> Dict[str, List[str]]:
        return {f.path: [t for v in values_at(doc, f.path) for t in f.index_analyzer.terms(v)] for f in self.by_path.values()}

    def matches(self, doc: dict, toks: Optional[Dict[str, List[str]]] = None) -> bool:
        toks = toks or self.field_tokens(doc)
        r = self._py(self.tree, doc, toks)
        return bool(r) if r is not None else True

    def _py(self, n, doc, toks) -> Optional[bool]:
        if isinstance(n, Bool):
            must = [self._py(c, doc, toks) for c in n.must]
            should = [self._py(c, doc, toks) for c in n.should]
            nots = [self._py(c, doc, toks) for c in n.must_not]
            must = [x for x in must if x is not None]
            should = [x for x in should if x is not None]
            nots = [x for x in nots if x is not None]
            if not (must or should or nots):
                return None
            ok = all(must) and not any(nots)
            if should and not must:
                ok = ok and any(should)
            return ok
        res = None
        for f in self._targets(n):
            r = self._py_field(n, f, toks.get(f.path, []))
            if r is not None:
                res = bool(res) or r
        return res

    def _py_field(self, n, f: TextField, ft: List[str]) -> Optional[bool]:
        if isinstance(n, Phrase) or (n.kind == "term" and len(f.analyzer.terms(n.text)) > 1):
            words = n.words if isinstance(n, Phrase) else [n.text]
            toks = [t for w in words for t in f.analyzer.terms(w)]
            if not toks:
                return None
            slop = n.slop if isinstance(n, Phrase) else 0
            for i, t in enumerate(ft):
                if t != toks[0]:
                    continue
                j, ok = i, True
                for nxt in toks[1:]:
                    window = ft[j + 1:j + 2 + slop]
                    if nxt not in window:
                        ok = False
                        break
                    j = j + 1 + window.index(nxt)
                if ok:
                    return True
            return False
        if n.kind == "term":
            toks = f.analyzer.terms(n.text)
            return None if not toks else toks[0] in ft
        if n.kind == "prefix":
            p = n.text.lower()
            return any(t.startswith(p) for t in ft) if p else None
        if n.kind == "wildcard":
            rx = re.compile("^" + _wild_to_rx(n.text, ".") + "$", re.I)
            return any(rx.match(t) for t in ft)
        if n.kind == "regex":
            rx = re.compile("^(?:" + n.text + ")$", re.I)
            return any(rx.match(t) for t in ft)
        if n.kind == "fuzzy":
            w = n.text.lower()
            return any(damerau(w, t, n.fuzz) <= n.fuzz for t in ft)
        return None


def compile_query(index, text: str, *, syntax: str = "simple", mode: str = "any",
                  fields: Optional[Sequence[str]] = None, synonym_maps: Optional[Dict[str, Synonyms]] = None) -> TextQuery:
    all_paths = [p for p, _, _ in leaf_text_fields(index)]
    names = list(fields) if fields else all_paths
    tf_all = text_fields(index, all_paths, synonym_maps)
    by = {t.path: t for t in tf_all}
    return TextQuery(parse_query(text, syntax, mode), [by[n] for n in names], tf_all)
