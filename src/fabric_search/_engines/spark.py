"""Search on a Lakehouse index with Spark.

Runs vector, keyword, hybrid and filtered queries as Spark jobs over the Delta tables of a
SparkLakehouseStore. A query takes seconds, not milliseconds: use it in notebooks and batch jobs, and use an
Eventhouse index for applications. It reads only; the source table is written with Spark.

Not supported (a clear error is raised): facets, suggestions, compression, scoring profile text weights,
search on part of the text fields, prefix, wildcard, regular expression and fuzzy terms, and encryption.
"""
from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

from .engine import _jsonable, _ms
from .keyword_index import KeywordIndex
from .kql import EXACT_MAX_ROWS, MAX_NPROBE_BOOST, MIN_SELECTIVITY
from .._query.fusion import rrf
from .._query.odata import conj, to_spark_sql
from .._query.plan import EFFORT_FACTOR, Plan, RankedResult, order_hits
from ..exceptions import FeatureNotSupportedError, ResourceNotFoundError


def _unsupported(what: str, hint: str = "Use an Eventhouse index."):
    return FeatureNotSupportedError(f"{what} on a Lakehouse index", hint)


class SparkEngine:
    """Runs a SearchClient over a Lakehouse vector index: SearchClient(None, name, engine=SparkEngine(store, index),
    index_definition=index). Facets and suggestions need an Eventhouse."""

    supports_window = True
    supports_ordered_window = True

    def __init__(self, store, index, keyword_index: Optional[KeywordIndex] = None):
        vectors = index.vector_fields()
        if len(vectors) != 1 or vectors[0].name != store.vec_col or index.key_field.name != store.id_col:
            raise ValueError("the index definition must name the key and the one vector column of the store")
        profile = index.vector_profile(vectors[0])
        if profile.metric != store.metric:
            raise ValueError(f"the index definition uses another metric than the store ({store.metric})")
        if profile.compression is not None:
            raise _unsupported("vector compression")
        if index.encryption_key:
            raise _unsupported("field encryption")
        self.store, self.index = store, index
        self.keyword = keyword_index or (KeywordIndex(store.spark, store, index)
                                         if any(f.searchable and f.type == "Edm.String" for f in index.fields) else None)

    def get_index(self, name: str, cred=None):
        if name != self.index.name:
            raise ResourceNotFoundError(f"index {name!r} not found", status_code=404)
        return self.index

    # ------------------------------------------------------------------ source rows
    def _key(self):
        return self.store._col(self.store.id_col).cast("string")

    def _rows(self, node=None):
        df = self.store._source_df()
        return df if node is None else df.where(to_spark_sql(node, self.index))

    def _ids(self, node=None):
        return self._rows(node).select(self._key().alias("id")).where("id IS NOT NULL").distinct()

    def _live(self, node=None):
        """Ids that pass the filter. None means every indexed id: only the change feed reports deletes, so the
        other change modes always check that the source row still exists."""
        return None if node is None and self.store.change_mode == "cdf" else self._ids(node)

    def document_count(self, index, cred=None, security=None) -> int:
        return int(self._rows(security).count())

    def fetch(self, index, ids, select, cred=None, security=None) -> dict:
        if not ids:
            return {}
        cols = [self.store._col(c) for c in dict.fromkeys(select)]
        rows = self._rows(security).where(self._key().isin([str(i) for i in ids])) \
            .select(self._key().alias("fvs_id"), *cols).collect()
        out = {}
        for r in rows:
            d = r.asDict(recursive=True)
            out[d.pop("fvs_id")] = {k: _clean(v) for k, v in d.items()}
        return out

    def sample_rows(self, *args, **kwargs):
        raise _unsupported("suggest and autocomplete")

    def index_actions(self, *args, **kwargs):
        raise _unsupported("writing documents", "Write to the source table with Spark, then update the index.")

    # ------------------------------------------------------------------ vector queries
    def _vector(self, plan: Plan, leg, node) -> list:
        from .._indexing.stores.spark_common import score_dataframe
        st = self.store.read_state()
        if st is None:
            raise RuntimeError("no active index: build the index first")
        if leg.dims != st.dim:
            raise ValueError(f"the index definition has {leg.dims} dimensions, the active index has {st.dim}")
        mode = "preFilter" if plan.security is not None else plan.filter_mode
        k = leg.candidate_limit(mode, node is not None)
        pre = node if mode == "preFilter" or leg.exhaustive else None

        def exact():
            df = self._rows(pre).select(self._key().alias("id"), self.store._col(self.store.vec_col).alias("embedding"))
            return score_dataframe(self.store.spark, df.where("embedding IS NOT NULL"), leg.vector, k,
                                   self.store.metric, normalize_rows=True)

        nprobe, eligible = leg.nprobe or max(1, round(st.nprobe * EFFORT_FACTOR.get(leg.effort or "balanced", 1))), None
        use_exact = leg.exhaustive
        if pre is not None and not use_exact:
            eligible, total = int(self._rows(pre).count()), int(self.store.count_source_rows())
            selectivity = eligible / max(total, 1)
            use_exact = eligible <= EXACT_MAX_ROWS or selectivity < MIN_SELECTIVITY
            nprobe = math.ceil(nprobe * min(MAX_NPROBE_BOOST, 1 / math.sqrt(max(selectivity, 1e-9))))
        if use_exact:
            hits = exact()
        else:
            live = self._live(pre)
            while True:                                    # probe more lists while the filter leaves too few rows
                nprobe = min(nprobe, st.nlist)
                candidates, _ = self.store.search_candidates(st, leg.vector, nprobe, allowed_ids=live)
                hits = score_dataframe(self.store.spark, candidates, leg.vector, k, self.store.metric,
                                       normalize_col="_norm")
                if eligible is None or len(hits) >= min(k, eligible) or nprobe >= st.nlist:
                    break
                nprobe *= 2
        ranked = sorted(zip(hits["id"].astype(str), hits["score"].astype(float)), key=lambda x: (-x[1], x[0]))
        if node is not None and pre is None:               # postFilter and strictPostFilter
            ids = [i for i, _ in ranked]
            keep = {r["id"] for r in self._rows(node).where(self._key().isin(ids)).select(self._key().alias("id")).collect()}
            ranked = [(i, score) for i, score in ranked if i in keep]
        for threshold in (leg.min_similarity, leg.min_search_score):
            if threshold is not None:
                ranked = [(i, score) for i, score in ranked if score >= threshold]
        return ranked[:leg.k]

    # ------------------------------------------------------------------ keyword queries
    def _text(self, plan: Plan, leg, node, want_count: bool):
        """(ranked list, number of matches or None)"""
        from pyspark.sql import functions as F
        kw = self.keyword
        if kw is None or set(leg.fields) != set(kw.fields):
            raise _unsupported("search_fields with a part of the text fields")
        if leg.field_weights:
            raise _unsupported("text weights of a scoring profile")
        predicate, needed, verify = _predicate(leg.query)
        visible = self._ids(plan.security) if plan.security is not None else None
        found = kw.candidates(leg.query.scoring, needed, predicate, self._live(conj(node)), visible)
        ordered = found.orderBy(F.col("score").desc(), F.col("id"))
        if not verify:
            ranked = [(r["id"], float(r["score"])) for r in ordered.limit(leg.k).collect()]
            return ranked, (int(found.count()) if want_count else None)
        # The keyword index has no word positions: phrases are checked against the text of the candidates.
        limit = max(200, leg.k * 4)
        while True:
            rows = ordered.limit(limit).collect()
            docs = {}
            for i in range(0, len(rows), 1000):
                docs.update(self.fetch(self.index, [r["id"] for r in rows[i:i + 1000]], leg.fields))
            ranked = [(r["id"], float(r["score"])) for r in rows if r["id"] in docs and leg.query.matches(docs[r["id"]])]
            if len(rows) < limit or (len(ranked) >= leg.k and not want_count):
                return ranked[:leg.k], len(ranked)
            limit *= 4

    # ------------------------------------------------------------------ search
    def search(self, plan: Plan, cred=None, synonym_maps=None) -> RankedResult:
        t0 = time.perf_counter()
        if plan.facets:
            raise _unsupported("facets")
        plan.validate_recall()
        if any(leg.compression is not None for leg in plan.vectors):
            raise _unsupported("vector compression")
        node = plan.effective_filter()
        text_only = not plan.vectors
        lists, weights, total = [], [], None
        for leg in plan.vectors:
            lists.append(self._vector(plan, leg, plan.effective_filter(leg)))
            weights.append(leg.weight)
        texts = ([plan.text] if plan.text is not None else []) + list(plan.extra_text)
        for leg in texts:
            ranked, n = self._text(plan, leg, node, plan.include_total_count and text_only and len(texts) == 1)
            lists.append(ranked)
            weights.append(leg.weight)
            total = n if total is None else total
        ordered = bool(plan.order_by and not plan.client_order)
        if plan.browse:
            from pyspark.sql import functions as F
            order = [F.col(f"`{c}`").desc_nulls_last() if desc else F.col(f"`{c}`").asc_nulls_last()
                     for c, desc in plan.order_by]
            rows = self._rows(node).orderBy(*order, self._key()).select(self._key().alias("id")).limit(plan.window)
            hits = [{"id": r["id"], "score": 1.0} for r in rows.collect()]
            if plan.include_total_count:
                total = int(self._rows(node).count())
        else:
            fused = lists[0] if len(lists) == 1 else rrf(lists, weights, plan.rrf_k)
            hits = [{"id": i, "score": score} for i, score in fused][:plan.rank_pool or plan.window]
            if plan.include_total_count and total is None:
                total = len(hits)
            if ordered:
                hits.sort(key=lambda h: (-h["score"], h["id"]))
                values = self.fetch(self.index, [h["id"] for h in hits], [c for c, _ in plan.order_by], security=node)
                hits = [h for h in hits if h["id"] in values]
                order_hits(hits, plan, values)
            if not plan.client_order:
                hits = hits[:plan.window]
        for r, h in enumerate(hits, 1):
            h["rank"] = r
        page = [h["id"] for h in hits[plan.fetch_from:plan.fetch_from + plan.fetch_count]]
        docs = self.fetch(self.index, page, [*plan.select, *plan.sort_select], security=plan.security)
        return RankedResult(hits, docs, total, {"engine_ms": _ms(t0)}, order_applied=ordered)


def _clean(v):
    if isinstance(v, list):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    return _jsonable(v)


def _predicate(query):
    """(Spark SQL over the array column `terms`, extra terms to read, whether candidates need a text check).

    A phrase becomes "contains every word" here, which can only keep too many rows; the check removes them."""
    from .._query.lucene import Bool, Phrase
    from .._query.odata import _sql_str
    needed: List[str] = []

    def ev(n) -> Tuple[Optional[str], bool]:
        """(SQL, exact). SQL that is not exact is true for too many rows, never for too few."""
        if isinstance(n, Bool):
            groups = [[ev(c) for c in group] for group in (n.must, n.should, n.must_not)]
            must, should = ([x for x, _ in g if x] for g in groups[:2])
            nots = [f"(NOT {x})" for x, exact in groups[2] if x and exact]
            parts = must + (["(" + " OR ".join(should) + ")"] if should and not must else []) + nots
            return ("(" + " AND ".join(parts) + ")" if parts else None), all(e for g in groups for _, e in g)
        if getattr(n, "field", None) is not None:
            raise _unsupported("a query that names a field")
        if not isinstance(n, Phrase) and n.kind != "term":
            raise _unsupported(f"a {n.kind} term")
        words = n.words if isinstance(n, Phrase) else [n.text]
        alternatives, exact = [], True
        for f in query.fields:
            toks = [t for w in words for t in f.analyzer.terms(w)]
            if toks:
                needed.extend(toks)
                exact = exact and len(toks) == 1
                alternatives.append("(" + " AND ".join(f"array_contains(terms, {_sql_str(t)})" for t in toks) + ")")
        return ("(" + " OR ".join(dict.fromkeys(alternatives)) + ")" if alternatives else None), exact

    sql, exact = ev(query.tree)
    if not query.scoring:
        raise _unsupported("a query with excluded terms only")
    return sql or "TRUE", needed, not exact
