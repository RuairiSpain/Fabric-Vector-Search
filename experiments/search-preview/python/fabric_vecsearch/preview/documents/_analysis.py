"""Text analysis (tier 2): built-in and custom analyzers, stemmers and synonym maps.

Analyzers run in the SDK, so Eventhouse stays a plain table: for every searchable field
that does not use the default analyzer (or lives inside a complex type) the SDK writes a
hidden column `fvs_t_<path>` holding the analyzed tokens, space-separated, at upload time.
Queries are analyzed with the field's search analyzer and matched against that column, so
stemming ("running" -> "run"), ASCII folding, n-grams and custom pipelines behave like
Azure AI Search without any server-side code.

Built-in analyzer names (AI Search names):
    standard.lucene (default), standardasciifolding.lucene, keyword, simple, stop, whitespace,
    pattern, en.lucene / en.microsoft (Porter stemming), es.*, fr.*, de.*, pt.*, it.*, nl.*
    (stop words + light stemming)
Custom: CustomAnalyzer(tokenizer_name, token_filters, char_filters) with the tokenizers,
token filters and char filters listed in TOKENIZERS / TOKEN_FILTERS / CHAR_FILTERS.
"""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ._text import ENGLISH_STOP_WORDS

Token = Tuple[str, int, int, int]          # (text, start, end, position)
DEFAULT_ANALYZERS = {None, "", "standard.lucene", "standard"}

STOP = {
    "en": ENGLISH_STOP_WORDS,
    "es": frozenset("""a al algo algunas algunos ante antes como con contra cual cuando de del desde donde durante e
        el ella ellas ellos en entre era es esa esas ese eso esos esta estas este esto estos fue ha hay la las le les
        lo los mas me mi mis mucho muy nada ni no nos o os otra otro para pero poco por porque que quien se ser si sin
        sobre su sus también te tiene todo tu tus un una uno unos y ya yo""".split()),
    "fr": frozenset("""au aux avec ce ces dans de des du elle en et eux il je la le les leur lui ma mais me même mes
        moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos
        votre vous c d j l à m n s t y été est""".split()),
    "de": frozenset("""aber als am an auch auf aus bei bin bis bist da dadurch daher darum das dass dein deine dem den
        der des dessen deshalb die dies dieser dieses doch dort du durch ein eine einem einen einer eines er es euer
        eure für hatte hatten hattest hattet hier hinter ich ihr ihre im in ist ja jede jedem jeden jeder jedes jener
        jenes jetzt kann kannst können könnt machen mein meine mit muß mußt musst müssen müßt nach nachdem nein nicht
        nun oder seid sein seine sich sie sind soll sollen sollst sollt sonst soweit sowie und unser unsere unter
        vom von vor wann warum was weiter weitere wenn wer werde werden werdet weshalb wie wieder wieso wir wird
        wirst wo woher wohin zu zum zur über""".split()),
    "pt": frozenset("""a ao aos as com como da das de do dos e é ela elas ele eles em entre era essa esse esta este
        eu foi há isso isto já mais mas me muito na nas nem no nos não o os ou para pela pelo por qual que quem se
        sem seu sua são também te tem um uma você""".split()),
    "it": frozenset("""a ad al alla alle anche che chi ci come con da dal dalla de dei del della delle di e ed gli
        ha i il in io la le lei lo loro ma mi ne nel nella non o per più quella quello questa questo se si sono su
        sua suo tra un una uno""".split()),
    "nl": frozenset("""aan al als bij dan dat de die dit door een en er had heb heeft het hij hoe ik in is je kan
        maar me met mij naar niet nog of om ook op over te tot u uit van voor want was wat we wel werd wie wij zal
        ze zei zich zij zijn zo""".split()),
}

_WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_LETTERS = re.compile(r"[^\W\d_]+", re.UNICODE)


# =========================================================================== Porter stemmer (English)
class PorterStemmer:
    """Martin Porter's 1980 algorithm (the en.lucene stemmer)."""

    _V = "aeiou"

    def _cons(self, w, i):
        c = w[i]
        if c in self._V:
            return False
        if c == "y":
            return i == 0 or not self._cons(w, i - 1)
        return True

    def _m(self, w, j):
        n, i = 0, 0
        while i <= j and self._cons(w, i):
            i += 1
        while i <= j:
            while i <= j and not self._cons(w, i):
                i += 1
            if i > j:
                break
            n += 1
            while i <= j and self._cons(w, i):
                i += 1
        return n

    def _vowel_in(self, w, j):
        return any(not self._cons(w, i) for i in range(j + 1))

    def _doublec(self, w, j):
        return j >= 1 and w[j] == w[j - 1] and self._cons(w, j)

    def _cvc(self, w, i):
        if i < 2 or not self._cons(w, i) or self._cons(w, i - 1) or not self._cons(w, i - 2):
            return False
        return w[i] not in "wxy"

    def _r(self, w, suf, rep, cond):
        stem = w[:len(w) - len(suf)]
        if cond(stem):
            return stem + rep
        return w

    def stem(self, w: str) -> str:
        if len(w) <= 2 or not w.isalpha():
            return w
        # 1a
        if w.endswith("sses"):
            w = w[:-2]
        elif w.endswith("ies"):
            w = w[:-2]
        elif w.endswith("ss"):
            pass
        elif w.endswith("s"):
            w = w[:-1]
        # 1b
        flag = False
        if w.endswith("eed"):
            if self._m(w, len(w) - 4) > 0:
                w = w[:-1]
        elif w.endswith("ed") and self._vowel_in(w, len(w) - 3):
            w, flag = w[:-2], True
        elif w.endswith("ing") and self._vowel_in(w, len(w) - 4):
            w, flag = w[:-3], True
        if flag:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif self._doublec(w, len(w) - 1) and w[-1] not in "lsz":
                w = w[:-1]
            elif self._m(w, len(w) - 1) == 1 and self._cvc(w, len(w) - 1):
                w += "e"
        # 1c
        if w.endswith("y") and self._vowel_in(w, len(w) - 2):
            w = w[:-1] + "i"
        m0 = lambda s: self._m(s, len(s) - 1) > 0      # noqa: E731
        m1 = lambda s: self._m(s, len(s) - 1) > 1      # noqa: E731
        # 2
        for suf, rep in (("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"),
                         ("bli", "ble"), ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"),
                         ("ization", "ize"), ("ation", "ate"), ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
                         ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
                         ("logi", "log")):
            if w.endswith(suf):
                w = self._r(w, suf, rep, m0)
                break
        # 3
        for suf, rep in (("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"),
                         ("ful", ""), ("ness", "")):
            if w.endswith(suf):
                w = self._r(w, suf, rep, m0)
                break
        # 4
        for suf in ("al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou",
                    "ism", "ate", "iti", "ous", "ive", "ize"):
            if w.endswith(suf):
                stem = w[:-len(suf)]
                if suf == "ion":
                    if stem and stem[-1] in "st" and m1(stem):
                        w = stem
                elif m1(stem):
                    w = stem
                break
        # 5a
        if w.endswith("e"):
            stem = w[:-1]
            m = self._m(stem, len(stem) - 1)
            if m > 1 or (m == 1 and not self._cvc(stem, len(stem) - 1)):
                w = stem
        # 5b
        if self._m(w, len(w) - 1) > 1 and self._doublec(w, len(w) - 1) and w.endswith("l"):
            w = w[:-1]
        return w


_PORTER = PorterStemmer()


def light_stem(lang: str, w: str) -> str:
    """Light (plural / gender) stemmers for es, fr, de, pt, it, nl - like Lucene's *LightStemmer."""
    if len(w) < 5:
        return w
    if lang in ("es", "pt"):
        for suf in ("ces", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[:-len(suf)] + ("z" if suf == "ces" else "")
                break
        if w[-1] in "aoe" and len(w) > 4:
            w = w[:-1]
        return w
    if lang == "fr":
        for suf in ("aux", "eaux", "es", "s", "x", "e"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[:-len(suf)] + ("al" if suf == "aux" else "")
        return w
    if lang == "it":
        return w[:-1] if w[-1] in "aeio" else w
    if lang == "de":
        for suf in ("ern", "em", "en", "er", "es", "e", "n", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[:-len(suf)]
        return w
    if lang == "nl":
        for suf in ("en", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[:-len(suf)]
    return w


def fold(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


# =========================================================================== building blocks
def tok_standard(text: str, max_len: int = 255) -> List[Token]:
    out = []
    for i, m in enumerate(_WORD.finditer(text or "")):
        t = m.group(0)
        for j in range(0, len(t), max_len):
            out.append((t[j:j + max_len], m.start() + j, min(m.end(), m.start() + j + max_len), len(out)))
    return out


def tok_regex(pattern: str, gaps: bool = True) -> Callable[[str], List[Token]]:
    rx = re.compile(pattern)

    def run(text):
        out = []
        if gaps:
            pos = 0
            for m in rx.finditer(text or ""):
                if m.start() > pos:
                    out.append((text[pos:m.start()], pos, m.start(), len(out)))
                pos = m.end()
            if pos < len(text or ""):
                out.append((text[pos:], pos, len(text), len(out)))
        else:
            for m in rx.finditer(text or ""):
                out.append((m.group(0), m.start(), m.end(), len(out)))
        return out
    return run


def tok_keyword(text: str) -> List[Token]:
    return [(text, 0, len(text), 0)] if text else []


def _ngrams(tokens: List[Token], lo: int, hi: int, edge: bool, side: str = "front") -> List[Token]:
    out = []
    for t, a, b, p in tokens:
        if edge:
            for n in range(lo, min(hi, len(t)) + 1):
                out.append((t[:n], a, a + n, p) if side == "front" else (t[-n:], b - n, b, p))
        else:
            for n in range(lo, hi + 1):
                for i in range(0, len(t) - n + 1):
                    out.append((t[i:i + n], a + i, a + i + n, p))
    return out


TOKENIZERS: Dict[str, Callable[..., Callable[[str], List[Token]]]] = {
    "standard": lambda **k: lambda s: tok_standard(s, int(k.get("max_token_length", 255))),
    "standard_v2": lambda **k: lambda s: tok_standard(s, int(k.get("max_token_length", 255))),
    "classic": lambda **k: lambda s: tok_standard(s, int(k.get("max_token_length", 255))),
    "uax_url_email": lambda **k: tok_regex(r"https?://\S+|[\w.+-]+@[\w-]+\.[\w.]+|[^\W_]+(?:[-'][^\W_]+)*", gaps=False),
    "whitespace": lambda **k: tok_regex(r"\s+"),
    "keyword": lambda **k: tok_keyword,
    "keyword_v2": lambda **k: tok_keyword,
    "letter": lambda **k: lambda s: [(m.group(0), m.start(), m.end(), i) for i, m in enumerate(_LETTERS.finditer(s or ""))],
    "lowercase": lambda **k: lambda s: [(m.group(0).lower(), m.start(), m.end(), i)
                                        for i, m in enumerate(_LETTERS.finditer(s or ""))],
    "pattern": lambda **k: tok_regex(k.get("pattern", r"\W+"), gaps=int(k.get("group", -1)) == -1),
    "edgeNGram": lambda **k: lambda s: _ngrams(tok_standard(s), int(k.get("min_gram", 1)), int(k.get("max_gram", 2)), True),
    "nGram": lambda **k: lambda s: _ngrams(tok_standard(s), int(k.get("min_gram", 1)), int(k.get("max_gram", 2)), False),
    "path_hierarchy_v2": lambda **k: lambda s: [(s[:m.end()], 0, m.end(), i) for i, m in
                                                enumerate(re.finditer(r"[^/]+", s or ""))],
}


def _stem_filter(lang):
    if lang in ("en", "english", "porter"):
        return lambda toks: [(_PORTER.stem(t), a, b, p) for t, a, b, p in toks]
    code = {"spanish": "es", "french": "fr", "german": "de", "portuguese": "pt", "italian": "it", "dutch": "nl"}.get(lang, lang)
    return lambda toks: [(light_stem(code, t), a, b, p) for t, a, b, p in toks]


def _stopper(words: Iterable[str], ignore_case: bool = True):
    ws = {w.lower() for w in words} if ignore_case else set(words)
    return lambda toks: [x for x in toks if (x[0].lower() if ignore_case else x[0]) not in ws]


TOKEN_FILTERS: Dict[str, Callable[..., Callable[[List[Token]], List[Token]]]] = {
    "lowercase": lambda **k: lambda toks: [(t.lower(), a, b, p) for t, a, b, p in toks],
    "uppercase": lambda **k: lambda toks: [(t.upper(), a, b, p) for t, a, b, p in toks],
    "asciifolding": lambda **k: (lambda toks: [(fold(t), a, b, p) for t, a, b, p in toks] +
                                 ([(t, a, b, p) for t, a, b, p in toks if fold(t) != t] if k.get("preserve_original") else [])),
    "stopwords": lambda **k: _stopper(k.get("stopwords") or STOP.get(_lang(k.get("stopwords_list", "english")), ENGLISH_STOP_WORDS),
                                      bool(k.get("ignore_case", True))),
    "stop": lambda **k: _stopper(ENGLISH_STOP_WORDS),
    "porter_stem": lambda **k: _stem_filter("en"),
    "stemmer": lambda **k: _stem_filter(str(k.get("language", "english")).lower()),
    "kstem": lambda **k: _stem_filter("en"),
    "light_stemmer": lambda **k: _stem_filter(str(k.get("language", "english")).lower()),
    "edgeNGram_v2": lambda **k: lambda toks: _ngrams(toks, int(k.get("min_gram", 1)), int(k.get("max_gram", 2)), True,
                                                     str(k.get("side", "front"))),
    "nGram_v2": lambda **k: lambda toks: _ngrams(toks, int(k.get("min_gram", 1)), int(k.get("max_gram", 2)), False),
    "length": lambda **k: lambda toks: [x for x in toks if int(k.get("min_length", 0)) <= len(x[0]) <= int(k.get("max_length", 300))],
    "truncate": lambda **k: lambda toks: [(t[:int(k.get("length", 300))], a, b, p) for t, a, b, p in toks],
    "trim": lambda **k: lambda toks: [(t.strip(), a, b, p) for t, a, b, p in toks],
    "unique": lambda **k: lambda toks: list({t: (t, a, b, p) for t, a, b, p in reversed(toks)}.values())[::-1],
    "reverse": lambda **k: lambda toks: [(t[::-1], a, b, p) for t, a, b, p in toks],
    "elision": lambda **k: lambda toks: [(re.sub(r"^(?:l|m|t|qu|n|s|j|d|c)'", "", t, flags=re.I), a, b, p) for t, a, b, p in toks],
    "apostrophe": lambda **k: lambda toks: [(t.split("'")[0], a, b, p) for t, a, b, p in toks],
    "word_delimiter": lambda **k: lambda toks: [(w, a, b, p) for t, a, b, p in toks for w in re.split(r"[-_.]", t) if w],
}


def _lang(name: str) -> str:
    return {"english": "en", "spanish": "es", "french": "fr", "german": "de", "portuguese": "pt",
            "italian": "it", "dutch": "nl"}.get(str(name).lower().replace("_", ""), str(name)[:2].lower())


def char_html_strip(text: str) -> str:
    # replaces tags by spaces of the same length so offsets stay valid
    return html.unescape(re.sub(r"<[^>]*>", lambda m: " " * len(m.group(0)), text))


CHAR_FILTERS: Dict[str, Callable[..., Callable[[str], str]]] = {
    "html_strip": lambda **k: char_html_strip,
    "mapping": lambda **k: (lambda s: _apply_mappings(s, k.get("mappings") or [])),
    "pattern_replace": lambda **k: (lambda s: re.sub(k["pattern"], k.get("replacement", ""), s)),
}


def _apply_mappings(s: str, mappings: Sequence[str]) -> str:
    for m in mappings:
        a, _, b = m.partition("=>")
        s = s.replace(a.strip(), b.strip())
    return s


# =========================================================================== analyzers
class Analyzer:
    def __init__(self, name: str, tokenizer: Callable[[str], List[Token]],
                 filters: Sequence[Callable[[List[Token]], List[Token]]] = (),
                 char_filters: Sequence[Callable[[str], str]] = ()):
        self.name, self.tokenizer, self.filters, self.char_filters = name, tokenizer, list(filters), list(char_filters)

    def analyze(self, text: Optional[str]) -> List[Token]:
        s = "" if text is None else str(text)
        for cf in self.char_filters:
            s = cf(s)
        toks = self.tokenizer(s)
        for f in self.filters:
            toks = f(toks)
        return [t for t in toks if t[0]]

    def terms(self, text: Optional[str]) -> List[str]:
        return [t for t, _, _, _ in self.analyze(text)]


def _builtin(name: str) -> Optional[Analyzer]:
    low = TOKEN_FILTERS["lowercase"]()
    if name in DEFAULT_ANALYZERS:
        return Analyzer("standard.lucene", TOKENIZERS["standard"](), [low])
    if name == "standardasciifolding.lucene":
        return Analyzer(name, TOKENIZERS["standard"](), [low, TOKEN_FILTERS["asciifolding"]()])
    if name == "keyword":
        return Analyzer(name, tok_keyword)
    if name == "simple":
        return Analyzer(name, TOKENIZERS["lowercase"]())
    if name == "stop":
        return Analyzer(name, TOKENIZERS["lowercase"](), [_stopper(ENGLISH_STOP_WORDS)])
    if name == "whitespace":
        return Analyzer(name, TOKENIZERS["whitespace"]())
    if name == "pattern":
        return Analyzer(name, TOKENIZERS["pattern"](), [low])
    m = re.match(r"^([a-z]{2}(?:-[a-z]{2,4})?)\.(lucene|microsoft)$", name or "")
    if m:
        lang = m.group(1)[:2]
        stop = _stopper(STOP.get(lang, ()))
        stem = _stem_filter("en") if lang == "en" else _stem_filter(lang)
        filters = [low, TOKEN_FILTERS["elision"]()] if lang in ("fr", "it") else [low]
        if lang == "en":
            filters.append(TOKEN_FILTERS["apostrophe"]())
        return Analyzer(name, TOKENIZERS["standard"](), filters + [stop, stem])
    return None


def _component(registry: Dict[str, Callable], item, defs: Dict[str, object]):
    """item: a built-in name, or the name of a custom definition in the index."""
    name = getattr(item, "value", item)
    d = defs.get(name)
    if d is not None:
        kind = d.odata_kind
        params = {k: v for k, v in d.as_dict().items() if k not in ("_type", "name", "odata_kind")}
        return registry[kind](**params)
    if name not in registry:
        raise ValueError(f"unknown analysis component {name!r}")
    return registry[name]()


def build_analyzer(name: Optional[str], index=None) -> Analyzer:
    name = getattr(name, "value", name)
    for a in (getattr(index, "analyzers", None) or []):
        if a.name == name:
            if type(a).__name__ == "CustomAnalyzer":
                tdefs = {t.name: t for t in (index.tokenizers or [])}
                fdefs = {t.name: t for t in (index.token_filters or [])}
                cdefs = {t.name: t for t in (index.char_filters or [])}
                tok = _component(TOKENIZERS, a.tokenizer_name, tdefs)
                return Analyzer(a.name, tok, [_component(TOKEN_FILTERS, f, fdefs) for f in (a.token_filters or [])],
                                [_component(CHAR_FILTERS, c, cdefs) for c in (a.char_filters or [])])
            if type(a).__name__ == "PatternAnalyzer":
                filt = [TOKEN_FILTERS["lowercase"]()] if a.lower_case_terms is not False else []
                if a.stopwords:
                    filt.append(_stopper(a.stopwords))
                return Analyzer(a.name, tok_regex(a.pattern or r"\W+"), filt)
            if type(a).__name__ == "StopAnalyzer":
                return Analyzer(a.name, TOKENIZERS["lowercase"](), [_stopper(a.stopwords or ENGLISH_STOP_WORDS)])
            if type(a).__name__ == "LuceneStandardAnalyzer":
                filt = [TOKEN_FILTERS["lowercase"]()] + ([_stopper(a.stopwords)] if a.stopwords else [])
                return Analyzer(a.name, TOKENIZERS["standard"](max_token_length=a.max_token_length or 255), filt)
    b = _builtin(name)
    if b is None:
        raise ValueError(f"unknown analyzer {name!r}")
    return b


def field_analyzers(index, f) -> Tuple[Analyzer, Analyzer]:
    """(index-time, query-time) analyzers of one field."""
    ia = f.index_analyzer_name or f.analyzer_name
    qa = f.search_analyzer_name or f.analyzer_name
    return build_analyzer(ia, index), build_analyzer(qa, index)


def uses_custom_analysis(f) -> bool:
    return any(getattr(a, "value", a) not in DEFAULT_ANALYZERS
               for a in (f.analyzer_name, f.index_analyzer_name, f.search_analyzer_name))


# =========================================================================== synonym maps (Solr format)
class Synonyms:
    """'usa, united states, america' (equivalent) and 'colour => color' (explicit) rules."""

    def __init__(self, rules: Sequence[str], analyzer: Optional[Analyzer] = None):
        self.equiv: Dict[Tuple[str, ...], List[Tuple[str, ...]]] = {}
        self.explicit: Dict[Tuple[str, ...], List[Tuple[str, ...]]] = {}
        an = analyzer or build_analyzer(None)
        norm = lambda s: tuple(an.terms(s))     # noqa: E731
        for line in rules:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=>" in line:
                lhs, rhs = line.split("=>", 1)
                outs = [norm(x) for x in rhs.split(",") if norm(x)]
                for x in lhs.split(","):
                    if norm(x):
                        self.explicit.setdefault(norm(x), []).extend(outs)
            else:
                group = [norm(x) for x in line.split(",") if norm(x)]
                for g in group:
                    self.equiv.setdefault(g, []).extend([h for h in group if h != g])
        self.max_len = max([len(k) for k in list(self.equiv) + list(self.explicit)] or [1])

    @classmethod
    def parse(cls, text_or_rules, analyzer=None) -> "Synonyms":
        rules = text_or_rules.splitlines() if isinstance(text_or_rules, str) else list(text_or_rules)
        return cls(rules, analyzer)

    def expand(self, terms: Sequence[str]) -> Tuple[List[str], List[List[str]]]:
        """Returns (terms to keep, alternatives) where each alternative is a list of terms
        (multi-word synonyms become phrases). Explicit rules replace the input words."""
        keep, alts, i = [], [], 0
        terms = list(terms)
        while i < len(terms):
            hit = None
            for n in range(min(self.max_len, len(terms) - i), 0, -1):
                k = tuple(terms[i:i + n])
                if k in self.explicit or k in self.equiv:
                    hit = (k, n)
                    break
            if hit is None:
                keep.append(terms[i])
                i += 1
                continue
            k, n = hit
            if k in self.explicit:
                alts += [list(x) for x in self.explicit[k]]
            else:
                keep += list(k)
                alts += [list(x) for x in self.equiv[k]]
            i += n
        return keep, alts


def hidden_text_column(path: str) -> str:
    return "fvs_t_" + re.sub(r"[^A-Za-z0-9_]", "_", path.replace("/", "__"))


def leaf_text_fields(index) -> List[Tuple[str, object, bool]]:
    """(path, field, in_complex) for every searchable string leaf, complex sub-fields included."""
    out = []

    def walk(fields, prefix, inside):
        for f in fields:
            p = f"{prefix}/{f.name}" if prefix else f.name
            if f.fields:
                walk(f.fields, p, True)
            elif f.searchable and not f.is_vector and "String" in f.type:
                out.append((p, f, inside))
    walk(index.fields, "", False)
    return out


def needs_hidden_column(f, inside_complex: bool) -> bool:
    return inside_complex or uses_custom_analysis(f)


def validate_analyzer_columns(index) -> None:
    """Require distinct physical names for Eventhouse analyzer columns and declared fields."""
    declared = {f.name for f in index.fields}
    generated = set()
    for path, field, inside in leaf_text_fields(index):
        if not needs_hidden_column(field, inside):
            continue
        column = hidden_text_column(path)
        if column in declared:
            raise ValueError("a declared Eventhouse field overlaps an SDK-managed analyzer column")
        if column in generated:
            raise ValueError("multiple searchable fields map to the same SDK-managed Eventhouse analyzer column")
        generated.add(column)


def values_at(doc, path: str) -> List[str]:
    """All string values at a path; collections and complex collections flattened."""
    cur = [doc]
    for p in path.split("/"):
        nxt = []
        for c in cur:
            v = c.get(p) if isinstance(c, dict) else None
            if isinstance(v, list):
                nxt += v
            elif v is not None:
                nxt.append(v)
        cur = nxt
    return [str(x) for x in cur if x is not None and not isinstance(x, dict)]
