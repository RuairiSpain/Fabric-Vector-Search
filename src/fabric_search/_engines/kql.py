"""KQL generation for one-round-trip search on Eventhouse.

One request = one KQL query that does, server-side:
  * IVF probe of the e-means centroids per vector query (or exact scan when no index
    exists yet, when exhaustive=True, or when a preFilter is very selective)
  * the exact "tail" scan of rows ingested after the index watermark (fresh data)
  * BM25 over the searchable fields (df/idf computed in the same query)
  * weighted RRF fusion (k=60) when there is more than one ranked list
  * removal of deleted documents, ranking, and the documents for the first page
The client sends the query vector as a declared query parameter, never as text.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .generation import check_generation, current_source_rows, indexed_core
from .._query.plan import EFFORT_FACTOR, Plan, VectorLeg
from .._query.text import KQL_WORD_REGEX

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
EXACT_MAX_ROWS = 20_000
MIN_SELECTIVITY = 0.01
MAX_NPROBE_BOOST = 8.0
MAX_RESTRICTED_BM25_TERMS = 64
MAX_RESTRICTED_BM25_CLAUSES = 512
_RELEVANCE = "score desc, id asc"


def _cut(k: int, order: str = _RELEVANCE) -> str:
    return f" | sort by {order} | take {int(k)}"


def q(name: str) -> str:
    if not isinstance(name, str) or not name or len(name) > 1024:
        raise ValueError(f"bad identifier: {name!r}")
    if _IDENT.match(name):
        return name
    if "'" in name or "]" in name or "\\" in name or any(ord(c) < 32 for c in name):
        raise ValueError(f"identifier not allowed: {name!r}")
    return "['" + name + "']"


def s(value: str) -> str:
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


class Names:
    """Sidecar names created by fabric_search._indexing for (table, vector column)."""

    def __init__(self, table: str, key: str, vector: str, prefix: Optional[str] = None):
        self.table, self.key, self.vector = table, key, vector
        self.prefix = prefix or f"{table}_Vec"

    @property
    def state(self):
        return f"{self.prefix}State"

    def index(self, v: int):
        return f"{self.prefix}Index_v{int(v)}"

    def centroids(self, v: int):
        return f"{self.prefix}Centroids_v{int(v)}"


def state_query(n: Names) -> str:
    kql, _ = indexed_core()
    return kql.state_query(n)


def _score(metric: str, a: str, b: str) -> str:
    if metric == "cosine":
        return f"series_cosine_similarity({a}, {b})"
    if metric == "dotProduct":
        return f"series_dot_product({a}, {b})"
    if metric == "euclidean":  # higher is closer everywhere: negative squared distance
        return f"-(series_dot_product({b}, {b}) + series_dot_product({a}, {a}) - 2.0 * series_dot_product({a}, {b}))"
    raise ValueError(f"metric {metric} not supported")


def _iso(v: str) -> str:
    from .._indexing.stores.eventhouse import _iso as iso
    return iso(v)


def nprobe_for(leg: VectorLeg, st: dict) -> int:
    if leg.nprobe:
        return max(1, min(int(leg.nprobe), int(st["nlist"])))
    base = int(st.get("nprobe") or 1)
    return max(1, min(int(st["nlist"]), round(base * EFFORT_FACTOR.get(leg.effort or "balanced", 1.0))))


def _indexed_assignments(leg, st):
    check_generation(st.get("dim"), st.get("metric"), query_dim=leg.dims, query_metric=leg.metric)
    if leg.vector is None or len(leg.vector) != leg.dims:
        raise ValueError("query vector dimension does not match the bound vector field")
    kql, _ = indexed_core()
    return kql.current_assignments


def vector_leg(leg: VectorLeg, n: Names, st: Optional[dict], param: str, filter_kql: Optional[str],
               mode: str, source: str, source_at: str) -> List[str]:
    """let statements defining table `{leg.name}` (id, score), best first."""
    K, V = q(n.key), q(n.vector)
    name, m, k = "fvs_" + leg.name, leg.metric, int(leg.k)
    L: List[str] = []
    thr = []
    if leg.min_similarity is not None:
        thr.append(f"score >= {float(leg.min_similarity)!r}")
    if leg.min_search_score is not None:
        thr.append(f"score >= {float(leg.min_search_score)!r}")
    thr_s = (" | where " + " and ".join(thr)) if thr else ""
    exact_rows = (f" | where array_length(todynamic({V})) == {leg.dims} | project id = tostring({K}),"
                  f" score = {_score(m, param, 'todynamic(' + V + ')')} | where isnotnull(score){_cut(k)}")
    if not st or not st.get("watermark") or leg.exhaustive:
        fw = f" | {filter_kql}" if filter_kql else ""
        L.append(f"let {name} = {source}{fw}{exact_rows}{thr_s};")
        return L
    current_assignments = _indexed_assignments(leg, st)
    v, nlist, np0 = int(st["index_version"]), int(st["nlist"]), nprobe_for(leg, st)
    wm = st.get("watermark")
    C, I = q(n.centroids(v)), q(n.index(v))
    probe = (f"{C} | project s = {_score(m, param, 'centroid')}, cluster_id"
             f"{_cut(nlist, 's desc, cluster_id asc')}"
             f" | extend rn = row_number() | where rn <= {name}_np | project cluster_id")
    pre = bool(filter_kql and mode == "preFilter")
    eligible = f"{source} | {filter_kql}" if pre else source
    # A null source timestamp cannot attest an assignment; score that live row exactly instead.
    current = (f"{eligible} | where {source_at} <= datetime({_iso(wm)}) and "
               f"array_length(todynamic({V})) == {leg.dims} | project id = tostring({K}), revision = {source_at}")
    indexed = current_assignments(I, f"{name}_probes", current)
    tail = (f"{eligible} | where (isnull({source_at}) or {source_at} > datetime({_iso(wm)}))"
            f" and array_length(todynamic({V})) == {leg.dims}"
            f" | project id = tostring({K}), embedding = todynamic({V})")
    score = f" | extend score = {_score(m, param, 'embedding')} | where isnotnull(score)"
    if pre:
        L.append(f"let {name}_allowed = {source} | {filter_kql} | project id = tostring({K});")
        L.append(f"let {name}_n = toscalar({name}_allowed | count);")
        L.append(f"let {name}_N = toscalar({source} | count);")
        L.append(f"let {name}_sel = todouble({name}_n) / todouble(max_of({name}_N, 1));")
        L.append(f"let {name}_exact = {name}_n <= {EXACT_MAX_ROWS} or {name}_sel < {MIN_SELECTIVITY};")
        L.append(f"let {name}_np = toint(min_of({nlist}, ceiling({np0} * min_of({MAX_NPROBE_BOOST}, "
                 f"1.0 / sqrt(max_of({name}_sel, 1e-9))))));")
        L.append(f"let {name}_probes = {probe};")
        L.append(f"let {name}_ivf = {indexed} | where not({name}_exact){score}"
                 f" | project id, score{_cut(k)};")
        L.append(f"let {name}_ex = {source} | where {name}_exact | {filter_kql}{exact_rows};")
        L.append(f"let {name}_tail = {tail} | where not({name}_exact){score} | project id, score{_cut(k)};")
        L.append(f"let {name} = union {name}_ivf, {name}_ex, {name}_tail{thr_s}{_cut(k)};")
        return L
    kk = leg.candidate_limit(mode, bool(filter_kql))
    L.append(f"let {name}_np = {np0};")
    L.append(f"let {name}_probes = {probe};")
    L.append(f"let {name}_ivf = {indexed}{score}"
             f" | project id, score{_cut(kk)};")
    L.append(f"let {name}_tail = {tail}{score} | project id, score{_cut(kk)};")
    L.append(f"let {name}_raw = materialize(union {name}_ivf, {name}_tail{_cut(kk)});")
    if filter_kql:  # postFilter / strictPostFilter: filter the candidates (cheap id lookups)
        L.append(f"let {name} = {name}_raw | join kind=leftsemi ({source} | where tostring({K}) in (({name}_raw | project id))"
                 f" | {filter_kql} | project id = tostring({K})) on id{thr_s}{_cut(k)};")
    else:
        L.append(f"let {name} = {name}_raw{thr_s}{_cut(k)};")
    return L


def compressed_vector_leg(leg: VectorLeg, n: Names, st: Optional[dict], param: str, qparam: str, q_codes: List[int],
                          filter_kql: Optional[str], source: str, source_at: str) -> List[str]:
    """Tier 2 compression: score candidates on int8 / binary codes, then rescore with the originals."""
    from .._query.quantization import code_column, kql_score
    K, V = q(n.key), q(n.vector)
    spec = leg.compression
    name, m, k = "fvs_" + leg.name, leg.metric, int(leg.k)
    kc = leg.candidate_limit("preFilter", bool(filter_kql))
    dims = int(spec.truncate or leg.dims or len(leg.vector or []))
    L: List[str] = []
    thr = []
    if leg.min_similarity is not None:
        thr.append(f"score >= {float(leg.min_similarity)!r}")
    if leg.min_search_score is not None:
        thr.append(f"score >= {float(leg.min_search_score)!r}")
    thr_s = (" | where " + " and ".join(thr)) if thr else ""
    restrict = ""
    fw = f" | {filter_kql}" if filter_kql else ""
    if st and st.get("watermark") and not spec.discard_originals:
        current_assignments = _indexed_assignments(leg, st)
        v, nlist, np0 = int(st["index_version"]), int(st["nlist"]), nprobe_for(leg, st)
        C, I = q(n.centroids(v)), q(n.index(v))
        L.append(f"let {name}_np = {np0};")
        L.append(f"let {name}_probes = {C} | project s = {_score(m, param, 'centroid')}, cluster_id"
                 f"{_cut(nlist, 's desc, cluster_id asc')}"
                 f" | extend rn = row_number() | where rn <= {name}_np | project cluster_id;")
        wm = st.get("watermark")
        current = (f"{source}{fw} | where {source_at} <= datetime({_iso(wm)}) and "
                   f"array_length(todynamic({V})) == {leg.dims} | project id = tostring({K}), revision = {source_at}")
        L.append(f"let {name}_ids = {current_assignments(I, f'{name}_probes', current, ids_only=True)} | project id;")
        restrict = (f" | where tostring({K}) in ({name}_ids) or isnull({source_at})"
                    f" or {source_at} > datetime({_iso(wm)})")
    QC = q(code_column(n.vector))
    score = kql_score(spec, m, n.vector, qparam, q_codes, dims)
    originals = f" and array_length(todynamic({V})) == {leg.dims}" if not spec.discard_originals else ""
    L.append(f"let {name}_cand = {source}{fw}{restrict} | where isnotempty({QC}){originals}"
             f" | project id = tostring({K}), score = {score} | where isnotnull(score){_cut(kc)};")
    if spec.rescore:
        L.append(f"let {name} = {source}{fw} | where tostring({K}) in (({name}_cand | project id))"
                 f" | where isnotempty({V}) | project id = tostring({K}), score = {_score(m, param, 'todynamic(' + V + ')')}"
                 f" | where isnotnull(score){thr_s}{_cut(k)};")
    else:
        L.append(f"let {name} = {name}_cand{thr_s}{_cut(k)};")
    return L


def _text_legs(plan):
    return ([plan.text] if plan.text is not None else []) + list(plan.extra_text)


class _RestrictedTextBudget:
    def __init__(self):
        self.terms = self.clauses = 0

    def charge(self, query, leg=None):
        if leg is not None:
            self.terms += len(query.scoring) + len(query.prefixes)
            # Each term emits per-field predicates; prefixes repeat across score groups.
            groups = {float((leg.field_weights or {}).get(f.path, 1.0)) for f in query.fields}
            self.clauses += (1 + len(query.fields) + len(query.scoring) * len(query.fields)
                             + len(query.prefixes) * len(groups))
        if self.terms <= MAX_RESTRICTED_BM25_TERMS and self.clauses <= MAX_RESTRICTED_BM25_CLAUSES:
            terms_left = MAX_RESTRICTED_BM25_TERMS - self.terms if leg is None else None
            clauses, terms = query.expanded_predicate_cost(MAX_RESTRICTED_BM25_CLAUSES - self.clauses, terms_left)
            self.terms += terms
            self.clauses += clauses
            if self.terms <= MAX_RESTRICTED_BM25_TERMS and self.clauses <= MAX_RESTRICTED_BM25_CLAUSES:
                return
        raise ValueError("restricted search exceeds the expanded text term or clause budget")


@dataclass(frozen=True)
class _SearchFilters:
    main: Optional[str]
    policy: Optional[str]
    vectors: Dict[str, Optional[str]]


def prepare_search_filters(plan: Plan, synonym_maps=None, *, validate_only: bool = False) -> Optional[_SearchFilters]:
    """Validate all restricted text together before rendering any filter."""
    from .._query.odata import KqlContext, text_predicates
    from .._query.lucene import compile_query

    main = plan.effective_filter()
    overrides = {leg.name: plan.effective_filter(leg) for leg in plan.vectors if leg.own_filter}
    compiled = {}

    def query(text, fields, syntax, mode):
        key = (text, tuple(fields or ()), syntax, mode)
        if key not in compiled:
            compiled[key] = compile_query(plan.index, text, syntax=syntax, mode=mode, fields=fields or None,
                                          synonym_maps=synonym_maps)
        return compiled[key]

    if plan.security is not None:
        budget = _RestrictedTextBudget()
        for leg in _text_legs(plan):
            budget.charge(leg.query, leg)
        for node in (main, plan.security, *overrides.values()):
            for pred in text_predicates(node):
                budget.charge(query(pred.query, pred.fields, pred.query_type, pred.mode))

    if validate_only:
        return None

    def render(node):
        result = KqlContext(plan.index, lambda *args: query(*args).kql()).compile(node)
        return result.pipe if result is not None else None

    return _SearchFilters(render(main), render(plan.security), {k: render(v) for k, v in overrides.items()})


def text_leg(leg, table: str, key: str, filter_kql: Optional[str], avg_len: Optional[float],
             k1: float = 1.2, b: float = 0.75, stats_filter_kql: Optional[str] = None, *,
             source: Optional[str] = None, stable_stats: bool = False) -> List[str]:
    """BM25 over the analyzed fields. Rows are selected by the compiled query predicate (Lucene
    semantics: must / should / must-not, phrases, prefixes, wildcards, fuzzy); scoring uses the
    analyzed query tokens with their boosts, per-field weights (scoring profile text weights),
    and constant scores for prefix matches.

    stats_filter_kql (a pipe segment) limits the rows that N and document frequencies are counted
    over. Pass the security-trimming filter, so that scores do not reveal how many hidden
    documents contain a term. With it, the average document length is also computed over that
    set (a sample of 20,000 visible rows) inside the query, instead of using avg_len."""
    if hasattr(leg, "text"):            # backwards compatible: text_leg(plan, ...)
        leg = leg.text
    T, K = source or q(table), q(key)
    N = "fvs_" + leg.name
    tq = leg.query
    fields = tq.fields
    terms = sorted(tq.scoring)
    ST = f"{N}_stats"
    L = [f"let {N}_tl = dynamic([{', '.join(s(x) for x in terms)}]);",
         f"let {N}_tb = dynamic({json.dumps({t: float(tq.scoring[t]) for t in terms})});",
         f"let {ST} = {T}{' | ' + stats_filter_kql if stats_filter_kql else ''};",
         f"let {N}_N = toscalar({ST} | count);"]
    all_toks = fields[0].tokens_kql if len(fields) == 1 else \
        "array_concat(" + ", ".join(f.tokens_kql for f in fields) + ")"
    if (stats_filter_kql or stable_stats) and fields:
        if stable_stats:
            sample = (f" | project id = tostring({K}), dl = array_length({all_toks})"
                      f"{_cut(20000, 'id asc')}")
        else:
            sample = f" | sample 20000 | extend dl = array_length({all_toks})"
        L.append(f"let {N}_avg = max_of(toreal(toscalar({ST}{sample}"
                 f" | summarize avg(dl))), 1e-9);")
        avg_expr = f"{N}_avg"
    else:
        avg_expr = repr(max(avg_len or 0.0, 1e-9))
    if terms:
        dfs = []
        for x in terms:
            cond = " or ".join(f"{f.has_col} has {s(x)}" for f in fields)
            dfs.append(f"({ST} | where {cond} | count | extend term = {s(x)})")
        L.append(f"let {N}_idf = union {', '.join(dfs)} | where Count > 0"
                 f" | project term, idf = log(1.0 + ({N}_N - Count + 0.5) / (Count + 0.5));")
    else:
        L.append(f"let {N}_idf = datatable(term:string, idf:real)[];")
    fw = f" | {filter_kql}" if filter_kql else ""
    L.append(f"let {N}_m = {T}{fw} | where {tq.kql()};")
    groups: Dict[float, list] = {}
    for f in fields:
        groups.setdefault(float((leg.field_weights or {}).get(f.path, 1.0)), []).append(f)
    pref = "".join(f" or tok startswith {s(p)}" for p in tq.prefixes)
    branches = []
    for w, fl in groups.items():
        toks = fl[0].tokens_kql if len(fl) == 1 else "array_concat(" + ", ".join(f.tokens_kql for f in fl) + ")"
        branches.append(f"({N}_m | project id = tostring({K}), toks = {toks}, w = real({w!r})"
                        f" | extend dl = array_length(toks) | mv-expand tok = toks to typeof(string)"
                        f" | where tok in ({N}_tl){pref} | summarize tf = count() by id, tok, dl, w)")
    branches.append(f"({N}_m | project id = tostring({K}), tok = '', tf = long(0), dl = long(0), w = real(0))")
    L.append(f"""let {N} = union {', '.join(branches)}
    | lookup kind=leftouter {N}_idf on $left.tok == $right.term
    | extend s = iff(tf == 0, 0.0, w * coalesce(toreal({N}_tb[tok]), 1.0) * coalesce(idf, 1.0) * tf * {k1 + 1!r}
                 / (tf + {k1!r} * (1.0 - {b!r} + {b!r} * dl / {avg_expr})))
    | summarize score = sum(s) by id{_cut(leg.k)};""")
    return L


def _sort_columns(plan):
    # A requested key direction already resolves all ties; avoid a second key expression.
    key = plan.index.key_field.name
    fields = []
    seen = set()
    for field, desc in plan.order_by:
        if field not in seen:
            fields.append((f"fvs_sort_{len(fields)}", field, desc))
            seen.add(field)
        if field == key:
            break
    parts = [f"{alias} desc nulls first" if desc else f"{alias} asc nulls last" for alias, _, desc in fields]
    order = ", ".join(parts + ([_RELEVANCE] if not any(field == key for _, field, _ in fields) else []))
    projection = "".join(f"{alias} = {q(field)}, " for alias, field, _ in fields)
    return order, projection


def _ambiguous(valid, filters):
    checks = [f"fvs_current | where not({valid}){' | ' + pipe if pipe else ''} | take 1"
              for pipe in dict.fromkeys(filters)]
    if len(checks) == 1:
        return f"toscalar({checks[0]} | count)"
    return f"toscalar(union ({'), ('.join(checks)}) | take 1 | count)"


def _doc_columns(select, key, *, reserved=()):
    used = set(select).union(reserved, {"id"})
    aliases = {}
    for name in select:
        if name == key:
            continue
        if name in reserved or name == "id":
            alias = "fvs_doc_" + str(len(aliases))
            while alias in used:
                alias += "_"
            used.add(alias)
            aliases[name] = alias
    return aliases


def _page_projection(select, key, aliases, *, precise=()):
    columns = [f"id = tostring({q(key)})"]
    for c in select:
        if c == key:
            continue
        col = q(c)
        if c in precise:
            # Kusto strings cannot be null; the empty string is mapped back by the SDK.
            columns.append(f"{q(aliases.get(c, c))} = format_datetime({col}, 'yyyy-MM-ddTHH:mm:ss.fffffffZ')")
        else:
            columns.append(f"{aliases[c]} = {col}" if c in aliases else col)
    return ", ".join(columns)


_SEARCH_DOC_RESERVED = {"score", "rank", "_total", "_ambiguous", "_present", "id1"}


def build_search(plan: Plan, names: Dict[str, Names], states: Dict[str, Optional[dict]],
                 avg_len: float = 0.0, bm25: Tuple[float, float] = (1.2, 0.75), *,
                 facet_sql: Optional[List[str]] = None,
                 synonym_maps=None, _prepared_filters: Optional[_SearchFilters] = None) -> Tuple[str, Dict[str, str]]:
    """Return (csl, query parameters); names and states are keyed by vector field."""
    from .kusto import vector_literal
    from .._query.quantization import encode
    plan.validate_recall()
    filters = _prepared_filters if _prepared_filters is not None else prepare_search_filters(plan, synonym_maps)
    filter_kql, stats_filter_kql = filters.main, filters.policy
    idx = plan.index
    T, K = q(idx.table), q(idx.key_field.name)
    L, source_at, valid = current_source_rows(T, K, (f.name for f in idx.fields))
    source = "fvs_source"
    params: Dict[str, str] = {}
    decl, lists = [], []
    for leg in plan.vectors:
        p = f"fvs_q_{leg.name}"
        decl.append(f"{p}:dynamic")
        params[p] = vector_literal(leg.vector)
        lf = filters.vectors.get(leg.name, filter_kql)
        if leg.compression is not None and not leg.exhaustive:
            codes, scale = encode(leg.vector, leg.compression, leg.metric)
            qp = f"fvs_qq_{leg.name}"
            if leg.compression.kind == "scalar":
                decl.append(f"{qp}:dynamic")
                params[qp] = "dynamic([" + ",".join(str(int(c)) for c in codes) + "])"
                L.append(f"let {qp}_s = real({float(scale or 0.0)!r});")
            L += compressed_vector_leg(leg, names[leg.field], states.get(leg.field), p, qp, codes, lf, source, source_at)
        else:
            mode = "preFilter" if plan.security is not None else plan.filter_mode
            L += vector_leg(leg, names[leg.field], states.get(leg.field), p, lf, mode, source, source_at)
        lists.append(("fvs_" + leg.name, leg.weight))
    texts = _text_legs(plan)
    for t in texts:
        L += text_leg(t, idx.table, idx.key_field.name, filter_kql, avg_len, *bm25,
                      stats_filter_kql=stats_filter_kql, source=source, stable_stats=bool(plan.order_by))
        lists.append(("fvs_" + t.name, t.weight))
    fw = f" | {filter_kql}" if filter_kql else ""
    secured = f"{source} | {stats_filter_kql}" if stats_filter_kql else source
    W = plan.window
    order, values = _sort_columns(plan) if not plan.client_order else (_RELEVANCE, "")
    if plan.browse:
        L.append(f"let fvs_ranked = materialize({source}{fw} | project {values}"
                 f"id = tostring({K}), score = 1.0"
                 f"{_cut(W, order if values else 'id asc')} | extend rank = row_number() | project id, score, rank);")
        population = "fvs_ranked"
    else:
        if len(lists) == 1:
            candidates = lists[0][0]
        else:
            parts = ", ".join(f"({nm} | sort by {_RELEVANCE} | extend r = row_number()"
                              f" | project id, c = {float(w)!r} / ({int(plan.rrf_k)}.0 + r))" for nm, w in lists)
            L.append(f"let fvs_fused = union {parts} | summarize score = sum(c) by id;")
            candidates = "fvs_fused"
        L.append(f"let fvs_alive = {secured} | project {values}id = tostring({K});")
        cap = plan.rank_pool or W
        # Materialize only the bounded scalar pool; joining to the authorized source invalidates order.
        joined = f"{candidates} | join kind=inner (fvs_alive) on id | project-away id1"
        if plan.rank_pool is not None:
            L.append(f"let fvs_pool = materialize({joined}{_cut(cap)});")
            population = "fvs_pool"
            ranked = f"fvs_pool{_cut(cap if plan.client_order else W, order)}"
        else:
            population = "fvs_ranked"
            ranked = joined + _cut(W)
        L.append(f"let fvs_ranked = materialize({ranked} | extend rank = row_number() | project id, score, rank);")
    lo, hi = int(plan.fetch_from), int(plan.fetch_from + plan.fetch_count)
    key = idx.key_field.name
    cols = list(dict.fromkeys([*plan.select, *plan.sort_select]))
    aliases = _doc_columns(cols, key, reserved=_SEARCH_DOC_RESERVED)
    precise = {c for c in plan.sort_select if idx.field(c).type == "Edm.DateTimeOffset"}
    proj = _page_projection(cols, key, aliases, precise=precise)
    L.append(f"let fvs_page_ids = fvs_ranked | where rank > {lo} and rank <= {hi} | project id;")
    L.append(f"let fvs_docs = {secured} | where tostring({K}) in (fvs_page_ids) | project {proj}, _present = true;")
    tail = "fvs_ranked | join kind=leftouter (fvs_docs) on id | project-away id1 | sort by rank asc"
    text_only = bool(texts and not plan.vectors)
    matched_text = None
    if text_only and (plan.include_total_count or plan.facets):
        if len(texts) == 1:
            matched_text = f"fvs_{texts[0].name}_m"
        else:
            parts = ", ".join(f"(fvs_{t.name}_m | project id = tostring({K}))" for t in texts)
            L.append(f"let fvs_text_matches = union {parts} | distinct id;")
            matched_text = f"{secured} | where tostring({K}) in (fvs_text_matches)"
    if plan.include_total_count:
        if text_only:
            L.append(f"let fvs_total = toscalar({matched_text} | count);")
        elif plan.browse:
            L.append(f"let fvs_total = toscalar({source}{fw} | count);")
        else:
            L.append(f"let fvs_total = toscalar({population} | count);")
    if plan.facets:
        from .._query.relevance import facet_kql
        if plan.browse:
            src = f"{source}{fw}"
        elif text_only:
            src = matched_text
        elif plan.facet_mode == "countAllResults" and plan.text is not None:
            src = (f"{secured} | where tostring({K}) in ((union (fvs_{plan.text.name}_m | project id = tostring({K})),"
                   f" ({population} | project id) | distinct id))")
        else:
            src = f"{secured} | where tostring({K}) in (({population} | project id))"
        for spec in plan.facets:
            tail += ";\n" + facet_kql(spec, idx, src)
    eligible = [filter_kql, *filters.vectors.values()]
    tail += f";\nprint _ambiguous = {_ambiguous(valid, eligible)}"
    if plan.include_total_count:
        tail += ", _total = fvs_total"
    head = f"declare query_parameters({', '.join(decl)});\n" if decl else ""
    return head + "\n".join(L) + "\n" + tail, params


def _source_read_query(table, key, fields, tail, policy, *, ids=None):
    # Capture the native ingestion stamp while projecting the bound schema, before revision joins.
    L, _, valid = current_source_rows(q(table), q(key), fields, ids=ids, project=True)
    fw = f" | {policy}" if policy else ""
    return "\n".join(L) + f"\nfvs_source{fw} | {tail};\nprint _ambiguous = {_ambiguous(valid, [policy])}"


def fetch_query(table: str, key: str, ids: List[str], select: List[str], fields, policy=None) -> str:
    proj = _page_projection(select, key, _doc_columns(select, key))
    return _source_read_query(table, key, fields, f"project {proj}", policy, ids=", ".join(s(i) for i in ids))


def sample_query(index, match, filter_pipe, columns, top, order_by=None):
    from .._query.analysis import validate_analyzer_columns

    # Engine callers can supply a schema without going through SearchClient binding.
    validate_analyzer_columns(index)
    key = index.key_field.name
    proj = _page_projection(columns, key, {})
    lim = f" | take {int(top)}"
    if order_by:
        sort = ", ".join(f"{q(c)} {'desc' if d else 'asc'}" for c, d in order_by)
        lim = f" | top {int(top)} by {sort}" if len(order_by) == 1 else f" | sort by {sort}{lim}"
    # The bound prefix query references every selected match field, including analyzed columns.
    fields = [f.name for f in index.fields]
    fields.extend(f.hidden_column for f in match.fields if f.hidden_column is not None)
    return _source_read_query(index.table, key, fields,
                              f"where {match.kql()}{lim} | project {proj}", filter_pipe)


def count_query(index, policy=None):
    return _source_read_query(index.table, index.key_field.name, (f.name for f in index.fields), "count", policy)


def avg_len_query(table: str, fields: List[str], sample_rows: int = 20_000) -> str:
    fl = [q(f) for f in fields]
    text_expr = fl[0] if len(fl) == 1 else "strcat(" + ', " ", '.join(f"tostring({f})" for f in fl) + ")"
    return (f"{q(table)} | sample {int(sample_rows)} | extend dl = array_length(extract_all(@\"({KQL_WORD_REGEX})\","
            f" tolower({text_expr}))) | summarize avg_len = avg(dl)")


def registry_table() -> str:
    return "FvsRegistry"


def registry_setup() -> str:
    # Generic table creation does not set or prove the independent wrapped-key retention contract.
    return (f".create-merge table {registry_table()} (kind:string, name:string, definition:dynamic, etag:string,"
            f" updated_at:datetime, deleted:bool)")


def registry_put(kind: str, name: str, definition: dict, etag: str, deleted: bool = False) -> str:
    payload = json.dumps(definition, separators=(",", ":")).replace("'", "''")
    return (f".set-or-append {registry_table()} <| print kind = {s(kind)}, name = {s(name)},"
            f" definition = parse_json(@'{payload}'), etag = {s(etag)}, updated_at = now(), deleted = {str(deleted).lower()}")


def registry_history(kind: str, name: str) -> str:
    return (f"{registry_table()} | where kind == {s(kind)} and name == {s(name)} | extend _it = ingestion_time()"
            f" | order by _it asc, etag asc | project name, definition, etag")


def registry_get(kind: str, name: Optional[str] = None) -> str:
    w = f" and name == {s(name)}" if name else ""
    return (f"{registry_table()} | where kind == {s(kind)}{w} | summarize arg_max(updated_at, *) by name"
            f" | where not(deleted) | project name, definition, etag")


def _registry_exact_latest(scope: str) -> str:
    # Keep ties and tombstones: neither an arbitrary latest row nor a hidden deletion proves absence.
    return (f"let scoped = materialize({registry_table()} | where {scope}); "
            "scoped | join kind=inner (scoped | summarize latest=max(updated_at) by name) on name"
            " | where updated_at == latest or isnull(updated_at) | project name, definition, etag, deleted")


def data_key_record_query(kind: str, name: str) -> str:
    return _registry_exact_latest(f"kind == {s(kind)} and name == {s(name)}")


def registry_checkpoint_query(name: str) -> str:
    return _registry_exact_latest(f"kind == {s('indexerState')} and name == {s(name)}")


def data_key_versions_query(index_name: str) -> str:
    """Visible rows only; never derive the expected rewrap inventory from this query."""
    namespace = s(f"{index_name}/")
    return _registry_exact_latest(f"kind == {s('dataKeyVersion')} and name startswith_cs {namespace}")
