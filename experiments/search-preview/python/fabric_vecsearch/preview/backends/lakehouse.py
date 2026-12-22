"""Lakehouse backend (Spark) over the root package's LakehouseStore.

Vector side   reuses the active index tables (<src>_vecindex_v<N>, <src>_veccentroids_v<N>).
              Filters are pushed down by a LEFT SEMI join with the filtered source ids, so
              Delta data skipping on the filter columns does the heavy lifting.
Keyword side  a BM25 inverted index kept in two Delta tables next to the source:
                  <src>_veckw_terms   term string, id string, tf int    (sorted / Z-ordered by term)
                  <src>_veckw_docs    id string, doc_len int
                  <src>_veckw_state   one JSON row per build / refresh (watermark, N, avg_len)
              built with KeywordIndex.build() and kept fresh with KeywordIndex.refresh()
              (same change modes as the vector index: cdf | column | antijoin).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Optional, Sequence

import pandas as pd

from ..filters import Expr, to_spark_sql
from ..text import ENGLISH_STOP_WORDS, BM25Params, bm25_idf
from .base import SearchBackend

_WORD_PATTERN = r"[^\W_]+(?:[-'][^\W_]+)*"


def _tokenizer_udf_body(stop_words):
    """Executor-side tokenizer, self-contained so executors need no extra package."""
    pattern, stops = _WORD_PATTERN, frozenset(stop_words or ())

    def tok(text):
        import re as _re
        if not text:
            return []
        return [t for t in (w.lower() for w in _re.findall(pattern, str(text))) if 1 <= len(t) <= 64 and t not in stops]
    return tok


class KeywordIndex:
    def __init__(self, spark, store, text_fields: Sequence[str], stop_words=ENGLISH_STOP_WORDS):
        if not text_fields:
            raise ValueError("text_fields required")
        self.spark, self.store = spark, store
        self.text_fields = list(text_fields)
        self.stop_words = stop_words
        src = store.src
        self.terms_table, self.docs_table, self.state_table = f"{src}_veckw_terms", f"{src}_veckw_docs", f"{src}_veckw_state"
        self._stats = None

    # ------------------------------------------------------------------ build / refresh
    def _tokenize_df(self, df):
        from pyspark.sql import functions as F
        tok = _tokenizer_udf_body(self.stop_words)
        fields = self.text_fields

        def fn(batches):
            from collections import Counter
            import pandas as _pd
            for pdf in batches:
                ids, terms, tfs, dids, dlens = [], [], [], [], []
                text = pdf[fields].fillna("").astype(str).agg(" ".join, axis=1) if len(fields) > 1 else pdf[fields[0]]
                for i, t in zip(pdf["id"].astype(str), text):
                    toks = tok(t)
                    dids.append(i); dlens.append(len(toks))
                    for term, c in Counter(toks).items():
                        ids.append(i); terms.append(term); tfs.append(c)
                yield _pd.DataFrame({"kind": ["t"] * len(ids) + ["d"] * len(dids),
                                     "term": terms + [None] * len(dids),
                                     "id": ids + dids,
                                     "n": tfs + dlens})

        cols = [F.col(self.store.id_col).cast("string").alias("id")] + [F.col(c).cast("string").alias(c) for c in fields]
        out = df.select(*cols).mapInPandas(fn, "kind string, term string, id string, n int").cache()
        terms = out.where("kind = 't'").select("term", "id", F.col("n").alias("tf"))
        docs = out.where("kind = 'd'").select("id", F.col("n").alias("doc_len"))
        return out, terms, docs

    def _watermark(self):
        st = self.store
        if st.change_mode == "cdf":
            return str(st._source_version())
        if st.change_mode == "column":
            from pyspark.sql import functions as F
            v = st._source_df().agg(F.max(st.change_column)).collect()[0][0]
            return None if v is None else str(v)
        return None

    def build(self) -> dict:
        """Full (re)build of the keyword index from the current source."""
        wm = self._watermark()
        src = self.store._source_df()
        if self.store.change_mode == "cdf" and wm is not None:
            src = self.spark.read.format("delta").option("versionAsOf", int(wm)).table(self.store.src)
        out, terms, docs = self._tokenize_df(src)
        terms.sortWithinPartitions("term").write.format("delta").mode("overwrite") \
            .option("overwriteSchema", "true").saveAsTable(self.terms_table)
        docs.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(self.docs_table)
        out.unpersist()
        try:
            self.spark.sql(f"OPTIMIZE {self.terms_table} ZORDER BY (term)")
        except Exception:
            pass
        return self._write_state("build", wm)

    def refresh(self) -> dict:
        """Partial update: re-tokenize only rows changed since the last build / refresh."""
        from pyspark.sql import functions as F
        st, prev = self.store, self.read_state()
        if prev is None:
            return self.build()
        id_s = F.col(st.id_col).cast("string").alias("id")
        if st.change_mode == "cdf":
            cur = st._source_version()
            if prev.get("watermark") is not None and cur <= int(prev["watermark"]):
                return prev
            ch = (self.spark.read.format("delta").option("readChangeFeed", "true")
                  .option("startingVersion", int(prev["watermark"]) + 1).table(st.src))
            changed = ch.select(id_s).distinct()
            wm = str(cur)
            src_now = self.spark.read.format("delta").option("versionAsOf", cur).table(st.src)
        elif st.change_mode == "column":
            src_now = st._source_df()
            changed = (src_now.where(F.col(st.change_column) > prev["watermark"]) if prev.get("watermark")
                       else src_now).select(id_s).distinct()
            wm = self._watermark()
        else:  # antijoin: new ids and ids that left the source (updates in place are not detected)
            src_now = st._source_df()
            ids_src = src_now.select(id_s).distinct()
            ids_kw = self.spark.table(self.docs_table).select("id")
            changed = ids_src.join(ids_kw, "id", "left_anti").union(ids_kw.join(ids_src, "id", "left_anti"))
            wm = None
        changed = changed.cache()
        n_changed = changed.count()
        if n_changed:
            changed.createOrReplaceTempView("_veckw_changed")
            for t in (self.terms_table, self.docs_table):
                self.spark.sql(f"DELETE FROM {t} WHERE id IN (SELECT id FROM _veckw_changed)")
            rows = src_now.withColumn("_sid", F.col(st.id_col).cast("string")).join(
                changed.withColumnRenamed("id", "_sid"), "_sid", "left_semi").drop("_sid")
            out, terms, docs = self._tokenize_df(rows)
            terms.write.format("delta").mode("append").saveAsTable(self.terms_table)
            docs.write.format("delta").mode("append").saveAsTable(self.docs_table)
            out.unpersist()
        changed.unpersist()
        return self._write_state("refresh", wm, {"changed_ids": int(n_changed)})

    def _write_state(self, action, wm, extra=None) -> dict:
        from pyspark.sql import functions as F
        agg = self.spark.table(self.docs_table).agg(F.count("*").alias("n"), F.avg("doc_len").alias("avg")).collect()[0]
        state = {"action": action, "watermark": wm, "n_docs": int(agg["n"] or 0), "avg_len": float(agg["avg"] or 0.0),
                 "text_fields": self.text_fields, "at": datetime.now(timezone.utc).isoformat(), **(extra or {})}
        self.spark.createDataFrame([(state["at"], json.dumps(state))], "at string, state string") \
            .write.format("delta").mode("append").saveAsTable(self.state_table)
        self._stats = state
        return state

    def read_state(self) -> Optional[dict]:
        try:
            r = self.spark.table(self.state_table).orderBy("at", ascending=False).limit(1).collect()
        except Exception:
            return None
        return json.loads(r[0]["state"]) if r else None

    # ------------------------------------------------------------------ query
    def search(self, terms: Sequence[str], k: int, allowed_ids_df=None, params: BM25Params = BM25Params()) -> pd.DataFrame:
        from pyspark.sql import functions as F
        stats = self._stats or self.read_state()
        if stats is None:
            raise RuntimeError("keyword index not built: run KeywordIndex.build()")
        self._stats = stats
        n, avg = stats["n_docs"], stats["avg_len"]
        t = self.spark.table(self.terms_table).where(F.col("term").isin(list(terms)))
        dfs = {r["term"]: r["df"] for r in t.groupBy("term").agg(F.count("*").alias("df")).collect()}
        if not dfs:
            return pd.DataFrame({"id": pd.Series(dtype=object), "score": pd.Series(dtype=float)})
        idf = self.spark.createDataFrame([(term, float(bm25_idf(n, d))) for term, d in dfs.items()], "term string, idf double")
        hits = t.join(F.broadcast(idf), "term").join(self.spark.table(self.docs_table), "id")
        if allowed_ids_df is not None:
            hits = hits.join(allowed_ids_df, "id", "left_semi")
        k1, b = float(params.k1), float(params.b)
        s = F.col("idf") * F.col("tf") * (k1 + 1) / (F.col("tf") + k1 * (1 - b + b * F.col("doc_len") / F.lit(max(avg, 1e-9))))
        out = hits.withColumn("s", s).groupBy("id").agg(F.sum("s").alias("score")) \
            .orderBy(F.col("score").desc(), F.col("id")).limit(int(k)).toPandas()
        return out if len(out) else pd.DataFrame({"id": pd.Series(dtype=object), "score": pd.Series(dtype=float)})


class LakehouseSearchBackend(SearchBackend):
    def __init__(self, spark, store, text_fields: Sequence[str] = (), bm25: Optional[BM25Params] = None,
                 keyword_index: Optional[KeywordIndex] = None):
        self.spark, self.store = spark, store
        self.metric = store.metric
        self.bm25 = bm25 or BM25Params()
        self.keyword = keyword_index or (KeywordIndex(spark, store, text_fields) if text_fields else None)
        self._total = None

    def _state(self):
        st = self.store.read_state()
        if st is None:
            raise RuntimeError("no active index; run full_index first")
        return st

    def _src(self):
        return self.store._source_df()

    def _allowed(self, flt: Optional[Expr]):
        # only the change feed shows deletes: in the other modes, check that the source row still exists
        if flt is None and self.store.change_mode not in ("column", "antijoin"):
            return None
        from pyspark.sql import functions as F
        if flt is None:
            return self._src().select(F.col(self.store.id_col).cast("string").alias("id"))
        return self._src().where(to_spark_sql(flt)).select(F.col(self.store.id_col).cast("string").alias("id"))

    def index_info(self):
        st = self._state()
        return {"dim": st.dim, "nlist": st.nlist, "nprobe": st.nprobe, "metric": st.metric,
                "index_version": st.index_version}

    def total_rows(self):
        if self._total is None:
            self._total = int(self.store.count_source_rows())
        return self._total

    def count(self, flt):
        return int(self._src().where(to_spark_sql(flt)).count()) if flt is not None else self.total_rows()

    def vector_search(self, query, k, nprobe, flt, exact):
        from fabric_vecindex.stores.spark_common import score_dataframe
        if exact:
            from pyspark.sql import functions as F
            df = self._src()
            if flt is not None:
                df = df.where(to_spark_sql(flt))
            df = df.select(F.col(self.store.id_col).cast("string").alias("id"),
                           F.col(self.store.vec_col).alias("embedding")).where("embedding IS NOT NULL")
            return score_dataframe(self.spark, df, query, k, self.metric, normalize_rows=True), {"path": "exact"}
        cand, probes = self.store.search_candidates(self._state(), query, nprobe, allowed_ids=self._allowed(flt))
        hits = score_dataframe(self.spark, cand, query, k, self.metric, normalize_col="_norm")
        return hits[["id", "score"]], {"path": "ivf", "probes": probes}

    def keyword_search(self, terms, k, flt):
        if self.keyword is None:
            raise ValueError("no text_fields configured: keyword search unavailable")
        return self.keyword.search(terms, k, self._allowed(flt), self.bm25)

    def filter_ids(self, ids, flt):
        from pyspark.sql import functions as F
        ids = [str(i) for i in ids]
        rows = (self._src().withColumn("_sid", F.col(self.store.id_col).cast("string"))
                .where(F.col("_sid").isin(ids)).where(to_spark_sql(flt)).select("_sid").collect())
        return {r["_sid"] for r in rows}

    def fetch(self, ids, columns):
        from pyspark.sql import functions as F
        cols = [c for c in columns if c != "id"]
        df = (self._src().withColumn("_sid", F.col(self.store.id_col).cast("string"))
              .where(F.col("_sid").isin([str(i) for i in ids]))
              .select(F.col("_sid").alias("id"), *[F.col(f"`{c}`") for c in cols]))
        return df.toPandas()
