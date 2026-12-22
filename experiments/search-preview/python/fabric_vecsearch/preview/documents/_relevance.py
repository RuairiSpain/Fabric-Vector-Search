"""Relevance features that run around the engine (tier 2 / 3):

facets              parse AI Search facet expressions, build KQL aggregations, compute in Python
highlights          @search.highlights fragments with pre/post tags
scoring profiles    text weights (server-side BM25) + freshness / magnitude / distance / tag functions
semantic captions   best passages per result (extractive), optional highlights
semantic answers    extractive answers, or LLM-extracted answers when a chat model is configured
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ._analysis import build_analyzer, values_at
from ._odata import _norm, haversine_km, point_of

# =========================================================================== facets
_DATE_INTERVALS = ("minute", "hour", "day", "week", "month", "quarter", "year")


@dataclass
class FacetSpec:
    field: str
    count: int = 10
    sort: str = "-count"                 # count | -count | value | -value
    interval: Any = None                 # number or a date interval name
    values: Optional[List[Any]] = None   # range boundaries
    timeoffset: Optional[str] = None

    @property
    def kind(self) -> str:
        return "range" if self.values else "interval" if self.interval is not None else "value"


def parse_facet(expr: str, index) -> FacetSpec:
    parts = [p.strip() for p in expr.split(",")]
    spec = FacetSpec(parts[0])
    f = _leaf(index, spec.field)
    if not f.facetable:
        raise ValueError(f"field {spec.field} is not facetable")
    for p in parts[1:]:
        k, _, v = p.partition(":")
        k = k.strip().lower()
        if k == "count":
            spec.count = int(v)
            if spec.count < 0:
                raise ValueError("facet count must be >= 0")
        elif k == "sort":
            if v not in ("count", "-count", "value", "-value"):
                raise ValueError("facet sort must be count, -count, value or -value")
            spec.sort = v
        elif k == "interval":
            spec.interval = v if v in _DATE_INTERVALS else float(v)
        elif k == "values":
            spec.values = [_typed(x, f) for x in v.split("|") if x != ""]
        elif k == "timeoffset":
            spec.timeoffset = v
        else:
            raise ValueError(f"unknown facet parameter {k!r}")
    if spec.kind == "interval" and isinstance(spec.interval, (int, float)) and spec.interval <= 0:
        raise ValueError("facet interval must be > 0")
    return spec


def _leaf(index, path: str):
    from ._odata import resolve
    try:
        return resolve(index, path.split("/"))
    except KeyError:
        raise ValueError(f"unknown facet field {path}") from None


def _elem(f) -> str:
    return f.type[len("Collection("):-1] if f.type.startswith("Collection(") else f.type


def _typed(x: str, f):
    t = _elem(f)
    if t in ("Edm.Int32", "Edm.Int64", "Edm.Int16", "Edm.Byte", "Edm.SByte"):
        return int(x)
    if t in ("Edm.Double", "Edm.Single", "Edm.Half"):
        return float(x)
    if t == "Edm.DateTimeOffset":
        return datetime.fromisoformat(x.replace("Z", "+00:00"))
    return x


def _iso(d) -> str:
    d = _norm(d)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ") if isinstance(d, datetime) else d


def _date_bin(d: datetime, unit: str) -> datetime:
    d = _norm(d)
    if unit == "minute":
        return d.replace(second=0, microsecond=0)
    if unit == "hour":
        return d.replace(minute=0, second=0, microsecond=0)
    if unit == "day":
        return d.replace(hour=0, minute=0, second=0, microsecond=0)
    if unit == "week":
        d0 = d.replace(hour=0, minute=0, second=0, microsecond=0)
        return d0 - timedelta(days=(d0.weekday() + 1) % 7)       # weeks start on Sunday, like KQL
    if unit == "month":
        return d.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if unit == "quarter":
        return d.replace(month=(d.month - 1) // 3 * 3 + 1, day=1, hour=0, minute=0, second=0, microsecond=0)
    return d.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)


def _finish(spec: FacetSpec, f, counts: Dict[Any, int]) -> List[Dict[str, Any]]:
    if spec.kind == "range":
        b = spec.values
        out = []
        for i in range(len(b) + 1):
            c = counts.get(i, 0)
            item: Dict[str, Any] = {"count": c}
            if i > 0:
                item["from"] = _iso(b[i - 1])
            if i < len(b):
                item["to"] = _iso(b[i])
            out.append(item)
        return out
    items = [{"value": _iso(v), "count": c} for v, c in counts.items() if v is not None]
    if spec.kind == "interval":
        items.sort(key=lambda x: x["value"])
        return items
    key = (lambda x: x["count"]) if spec.sort.endswith("count") else (lambda x: (x["value"] is None, x["value"]))
    items.sort(key=key, reverse=spec.sort.startswith("-"))
    if spec.sort.endswith("count"):
        items.sort(key=lambda x: (-x["count"], str(x["value"])) if spec.sort == "-count" else (x["count"], str(x["value"])))
    return items[:spec.count] if spec.count else items


def compute_facets(specs: Sequence[FacetSpec], index, docs: Sequence[dict]) -> Dict[str, List[Dict[str, Any]]]:
    out = {}
    for spec in specs:
        f = _leaf(index, spec.field)
        counts: Dict[Any, int] = {}
        for d in docs:
            vals = _raw_values(d, spec.field)
            seen = set()
            for v in vals:
                k = _bucket(spec, f, v)
                if k is None or k in seen:
                    continue
                seen.add(k)
                counts[k] = counts.get(k, 0) + 1
        out[spec.field] = _finish(spec, f, counts)
    return out


def _raw_values(doc, path):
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
    return cur


def _bucket(spec: FacetSpec, f, v):
    v = _norm(v)
    if spec.kind == "value":
        return v
    if spec.kind == "interval":
        if isinstance(spec.interval, str):
            return _date_bin(v, spec.interval) if isinstance(v, datetime) else None
        try:
            return math.floor(float(v) / spec.interval) * spec.interval
        except (TypeError, ValueError):
            return None
    b = [_norm(x) for x in spec.values]
    for i, bound in enumerate(b):
        try:
            if v < bound:
                return i
        except TypeError:
            return None
    return len(b)


def facet_kql(spec: FacetSpec, index, src: str) -> str:
    """One tabular statement over `src` returning (value, count) or (bucket, count)."""
    from ._odata import kql_lit
    from ._kql import q, s
    f = _leaf(index, spec.field)
    parts = spec.field.split("/")
    top = index.field(parts[0])
    pre = ""
    if top.type.startswith("Collection(") and len(parts) > 1:      # complex collection
        pre = f" | mv-expand fvs_fe = {q(parts[0])} to typeof(dynamic)"
        expr = "fvs_fe" + "".join(f"[{s(p)}]" for p in parts[1:])
    elif len(parts) > 1:
        expr = q(parts[0]) + "".join(f"[{s(p)}]" for p in parts[1:])
    else:
        expr = q(parts[0])
    if f.type.startswith("Collection("):
        pre += f" | mv-expand fvs_fv = {expr} to typeof(dynamic)"
        expr = "fvs_fv"
    t = _elem(f)
    cast = {"Edm.String": "tostring", "Edm.Boolean": "tobool", "Edm.DateTimeOffset": "todatetime"}.get(t, "toreal")
    v = f"{cast}({expr})"
    # collections: count documents, not elements (a document with two suites counts once)
    cnt = f"dcount(tostring({q(index.key_field.name)}), 4)" if pre else "count()"
    if spec.kind == "value":
        order = "Count desc, value asc" if spec.sort == "-count" else "Count asc, value asc" if spec.sort == "count" \
            else "value asc" if spec.sort == "value" else "value desc"
        lim = f" | sort by {order}" + (f" | take {int(spec.count)}" if spec.count else "")
        return f"{src}{pre} | summarize Count = {cnt} by value = {v}{lim}"
    if spec.kind == "interval":
        if isinstance(spec.interval, str):
            b = {"minute": f"bin({v}, 1m)", "hour": f"bin({v}, 1h)", "day": f"bin({v}, 1d)", "week": f"startofweek({v})",
                 "month": f"startofmonth({v})", "year": f"startofyear({v})",
                 "quarter": f"make_datetime(getyear({v}), (getmonth({v}) - 1) / 3 * 3 + 1, 1)"}[spec.interval]
        else:
            b = f"floor({v} / {float(spec.interval)!r}) * {float(spec.interval)!r}"
        return f"{src}{pre} | summarize Count = {cnt} by value = {b} | order by value asc"
    cases = ", ".join(f"{v} < {kql_lit(x)}, {i}" for i, x in enumerate(spec.values))
    return f"{src}{pre} | where isnotnull({v}) | summarize Count = {cnt} by value = case({cases}, {len(spec.values)})"


def facet_rows_to_result(spec: FacetSpec, index, rows: List[dict]) -> List[Dict[str, Any]]:
    f = _leaf(index, spec.field)
    counts = {}
    t = _elem(f)
    for r in rows:
        v = r.get("value")
        if spec.kind == "range":
            v = int(v)
        elif isinstance(v, str) and t == "Edm.DateTimeOffset":
            v = datetime.fromisoformat(v.replace("Z", "+00:00"))
        elif isinstance(v, float) and t in ("Edm.Int32", "Edm.Int64", "Edm.Int16") and v.is_integer():
            v = int(v)
        counts[v] = counts.get(v, 0) + int(r.get("Count") or 0)
    return _finish(spec, f, counts)


# =========================================================================== highlights
_SENT = re.compile(r"[^.!?\n]+[.!?]?", re.UNICODE)


def _matcher(terms: set, prefixes: Sequence[str]):
    return lambda tok: tok in terms or any(tok.startswith(p) for p in prefixes)


def highlight_text(text: str, analyzer, is_hit, pre: str, post: str, max_fragments: int = 5,
                   fragment_chars: int = 200) -> List[str]:
    if not text:
        return []
    frags = []
    for m in _SENT.finditer(text):
        sent = m.group(0).strip()
        if not sent:
            continue
        off = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
        hits = [(a, b) for t, a, b, _ in analyzer.analyze(sent) if is_hit(t)]
        if not hits:
            continue
        # keep a window around the first hit for long sentences
        lo, hi = 0, len(sent)
        if len(sent) > fragment_chars:
            lo = max(0, hits[0][0] - fragment_chars // 3)
            hi = min(len(sent), lo + fragment_chars)
        out, pos = [], lo
        for a, b in hits:
            if a < lo or b > hi or a < pos:
                continue
            out.append(sent[pos:a]); out.append(pre + sent[a:b] + post); pos = b
        out.append(sent[pos:hi])
        frags.append(("..." if lo > 0 else "") + "".join(out).strip() + ("..." if hi < len(sent) else ""))
        if len(frags) >= max_fragments:
            break
    return frags


def highlights_for(doc: dict, index, fields: Sequence[str], terms: set, prefixes: Sequence[str],
                   pre: str = "<em>", post: str = "</em>") -> Optional[Dict[str, List[str]]]:
    from ._analysis import field_analyzers
    from ._odata import resolve
    out = {}
    is_hit = _matcher(terms, prefixes)
    for path in fields:
        f = resolve(index, path.split("/"))
        ia, _ = field_analyzers(index, f)
        frags = []
        for v in values_at(doc, path):
            frags += highlight_text(v, ia, is_hit, pre, post)
        if frags:
            out[path] = frags
    return out or None


def parse_highlight_fields(v) -> List[Tuple[str, int]]:
    items = v.split(",") if isinstance(v, str) else list(v or [])
    out = []
    for it in items:
        it = it.strip()
        if not it:
            continue
        name, _, n = it.partition("-")
        out.append((name.strip(), int(n) if n.strip().isdigit() else 5))
    return out


# =========================================================================== scoring profiles
def _interp(kind: str, d: float) -> float:
    """d: normalised distance from the ideal value, 0 (best) .. 1 (edge of the boosting range)."""
    d = min(1.0, max(0.0, d))
    kind = (kind or "linear").lower()
    if kind == "constant":
        return 1.0 if d < 1.0 else 0.0
    if kind == "quadratic":
        return 1.0 - d * d
    if kind == "logarithmic":
        return 1.0 - math.log1p(d * (math.e - 1))
    return 1.0 - d


_DUR = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?$")


def parse_duration(s: str) -> timedelta:
    m = _DUR.match(s or "")
    if not m or not any(m.groups()):
        raise ValueError(f"boosting_duration must be an ISO-8601 duration like P30D or PT12H, got {s!r}")
    d, h, mi, se = m.groups()
    return timedelta(days=int(d or 0), hours=int(h or 0), minutes=int(mi or 0), seconds=float(se or 0))


def parse_scoring_parameters(params: Optional[Sequence[str]]) -> Dict[str, List[str]]:
    out = {}
    for p in params or []:
        name, sep, rest = p.partition("-")
        if not sep:
            raise ValueError(f"scoring parameter {p!r} must look like name-value1,value2")
        out[name] = [x for x in rest.split(",") if x != ""]
    return out


def _kind(fn) -> str:
    return getattr(fn, "type", None) or type(fn).__name__.replace("ScoringFunction", "").lower()


def profile_function_fields(profile) -> List[str]:
    return [fn.field_name for fn in (profile.functions or [])]


def apply_scoring_profile(profile, hits: List[dict], docs: Dict[str, dict], params: Dict[str, List[str]],
                          now: Optional[datetime] = None) -> None:
    """Multiplies each hit's score by the aggregated function boost, then re-ranks in place."""
    fns = profile.functions or []
    if not fns:
        return
    now = now or datetime.now(timezone.utc)
    agg = getattr(profile.function_aggregation, "value", profile.function_aggregation) or "sum"
    for h in hits:
        d = docs.get(h["id"], {})
        extras = []
        for fn in fns:
            k = _kind(fn)
            v = d.get(fn.field_name) if "/" not in fn.field_name else (values_at(d, fn.field_name) or [None])[0]
            f = 0.0
            if v is not None:
                if k == "freshness":
                    dur = parse_duration(fn.parameters.boosting_duration).total_seconds()
                    t = _norm(v)
                    if isinstance(t, datetime):
                        age = (now - t).total_seconds()
                        f = _interp(fn.interpolation, abs(age) / dur) if dur > 0 else 0.0
                elif k == "magnitude":
                    p = fn.parameters
                    lo, hi = float(p.boosting_range_start), float(p.boosting_range_end)
                    x = float(v)
                    inside = min(lo, hi) <= x <= max(lo, hi)
                    if inside:
                        f = _interp(fn.interpolation, abs(hi - x) / (abs(hi - lo) or 1.0))
                    elif p.should_boost_beyond_range_by_constant and ((x > hi) == (hi >= lo)):
                        f = 1.0
                elif k == "distance":
                    p = fn.parameters
                    ref = params.get(p.reference_point_parameter)
                    pt = point_of(v)
                    if ref and pt and len(ref) == 2:
                        km = haversine_km(pt[0], pt[1], float(ref[0]), float(ref[1]))
                        f = _interp(fn.interpolation, km / float(p.boosting_distance)) if km < float(p.boosting_distance) else 0.0
                elif k == "tag":
                    tags = set(params.get(fn.parameters.tags_parameter) or [])
                    have = set(v if isinstance(v, list) else [v])
                    f = 1.0 if tags & {str(x) for x in have} else 0.0
            extras.append((float(fn.boost) - 1.0) * f)
        if agg == "firstMatching":
            boost = next((x for x in extras if x != 0.0), 0.0)
        elif agg == "average":
            boost = sum(extras) / len(extras)
        elif agg == "minimum":
            boost = min(extras)
        elif agg == "maximum":
            boost = max(extras)
        else:
            boost = sum(extras)
        h["score"] = float(h["score"]) * max(0.0, 1.0 + boost)
    hits.sort(key=lambda h: (-h["score"], h["rank"]))
    for r, h in enumerate(hits, 1):
        h["rank"] = r


# =========================================================================== captions / answers
def _sentences(text: str) -> List[str]:
    return [m.group(0).strip() for m in _SENT.finditer(text or "") if len(m.group(0).strip()) > 2]


def caption_candidates(doc: dict, fields: Sequence[str]) -> List[str]:
    out = []
    for f in fields:
        for v in values_at(doc, f):
            out += _sentences(v)
    return out


def score_passage(passage: str, qterms: set, an) -> float:
    toks = an.terms(passage)
    if not toks or not qterms:
        return 0.0
    hit = {t for t in toks if t in qterms}
    coverage = len(hit) / len(qterms)
    density = sum(1 for t in toks if t in qterms) / (len(toks) ** 0.5)
    bigram = sum(1 for a, b in zip(toks, toks[1:]) if a in qterms and b in qterms)
    return coverage + 0.25 * density + 0.15 * bigram


def best_caption(doc: dict, fields: Sequence[str], query: str, highlight: bool, max_chars: int = 300,
                 pre: str = "<em>", post: str = "</em>") -> Optional[Dict[str, Any]]:
    an = build_analyzer("en.lucene")
    qterms = set(an.terms(query))
    cands = caption_candidates(doc, fields)
    if not cands:
        return None
    scored = sorted(((score_passage(c, qterms, an), i, c) for i, c in enumerate(cands)), key=lambda x: (-x[0], x[1]))
    sc, i, text = scored[0]
    # extend with the next sentence if short
    if len(text) < max_chars // 2 and i + 1 < len(cands):
        text = text + " " + cands[i + 1]
    text = text[:max_chars]
    hl = None
    if highlight:
        frags = highlight_text(text, an, lambda t: t in qterms, pre, post, 1, max_chars)
        hl = frags[0] if frags else None
    return {"text": text, "highlights": hl, "_score": sc}


def parse_answer_option(v: Optional[str]) -> Tuple[Optional[str], int, float]:
    """'extractive|count-3|threshold-0.7' -> ('extractive', 3, 0.7)."""
    if not v:
        return None, 1, 0.7
    kind, count, thr = None, 1, 0.7
    for part in str(getattr(v, "value", v)).split("|"):
        part = part.strip()
        if part.startswith("count-"):
            count = int(part[6:])
        elif part.startswith("threshold-"):
            thr = float(part[10:])
        elif part:
            kind = part
    if kind not in (None, "none", "extractive"):
        raise ValueError("query_answer must be 'extractive' (with |count-N and |threshold-X)")
    if not 1 <= count <= 10:
        raise ValueError("answer count must be 1..10")
    return (None if kind in (None, "none") else kind), count, thr


def parse_caption_option(v: Optional[str]) -> Tuple[Optional[str], bool]:
    if not v:
        return None, True
    kind, hl = None, True
    for part in str(getattr(v, "value", v)).split("|"):
        part = part.strip()
        if part.startswith("highlight-"):
            hl = part[10:].lower() == "true"
        elif part:
            kind = part
    if kind not in (None, "none", "extractive"):
        raise ValueError("query_caption must be 'extractive' (with |highlight-true|false)")
    return (None if kind in (None, "none") else kind), hl


_ANSWER_PROMPT = """You extract answers from search results. Question: {q}

Passages (key: text):
{p}

Return JSON {{"answers": [{{"key": "<passage key>", "text": "<the shortest exact span from that passage that answers the question>", "score": <0..1 confidence>}}]}}.
Use only spans copied from the passages. Return an empty list when no passage answers the question."""


def extract_answers(query: str, passages: List[Tuple[str, str, float]], count: int, threshold: float,
                    llm: Optional[Callable[[List[dict]], str]] = None) -> List[Dict[str, Any]]:
    """passages: (key, text, relevance 0..1). With llm(messages)->str the model picks spans."""
    an = build_analyzer("en.lucene")
    qterms = set(an.terms(query))
    if llm is not None and passages:
        body = "\n".join(f"{k}: {t}" for k, t, _ in passages)
        raw = llm([{"role": "user", "content": _ANSWER_PROMPT.format(q=query, p=body)}])
        try:
            m = re.search(r"\{.*\}", raw, re.S)
            items = json.loads(m.group(0) if m else raw).get("answers", [])
        except (ValueError, AttributeError):
            items = []
        texts = {k: t for k, t, _ in passages}
        out = []
        for it in items:
            k, txt = str(it.get("key")), str(it.get("text") or "")
            if k in texts and txt and txt in texts[k] and float(it.get("score") or 0) >= threshold:
                hl = highlight_text(txt, an, lambda t: t in qterms, "<em>", "</em>", 1, 1000)
                out.append({"key": k, "text": txt, "highlights": hl[0] if hl else None, "score": float(it["score"])})
        return out[:count]
    scored = []
    for k, text, rel in passages:
        for sent in _sentences(text):
            lex = score_passage(sent, qterms, an)
            cov = len({t for t in an.terms(sent) if t in qterms}) / max(1, len(qterms))
            s = 0.6 * cov + 0.4 * rel if rel is not None else cov
            if lex > 0:
                scored.append((s, k, sent))
    scored.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for s, k, sent in scored:
        if s < threshold or k in seen:
            continue
        seen.add(k)
        hl = highlight_text(sent, an, lambda t: t in qterms, "<em>", "</em>", 1, 1000)
        out.append({"key": k, "text": sent, "highlights": hl[0] if hl else None, "score": round(s, 4)})
        if len(out) >= count:
            break
    return out
