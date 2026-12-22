"""BM25 index of a Lakehouse table, kept in three Delta tables next to the source table:

    <src>_veckw_terms   term, id, tf        sorted by term
    <src>_veckw_docs    id, doc_len
    <src>_veckw_state   one JSON row per build or refresh (watermark, document count, average length)

refresh() finds changed rows the same way as the vector index (cdf, column or antijoin). The terms come
from the analyzers of the index definition, so a query matches as it does on an Eventhouse index.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Optional

BM25_K1, BM25_B = 1.2, 0.75


class KeywordIndex:
    def __init__(self, spark, store, index):
        self.spark, self.store, self.index = spark, store, index
        self.fields = [f.name for f in index.fields if f.searchable and not f.is_vector and f.type == "Edm.String"]
        if not self.fields:
            raise ValueError("the index has no searchable string fields")
        src = store.src
        self.terms_table, self.docs_table, self.state_table = (f"{src}_veckw_{x}" for x in ("terms", "docs", "state"))
        analysis = [[f.name, f.index_analyzer_name or f.analyzer_name or "standard.lucene"]
                    for f in index.fields if f.name in self.fields]
        parts = [analysis] + [[x.as_dict() for x in (getattr(index, a) or [])]
                              for a in ("analyzers", "tokenizers", "token_filters", "char_filters")]
        self.analysis = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    # ------------------------------------------------------------------ build / refresh
    def _tokenize(self, df):
        from pyspark.sql import functions as F
        fields, definition = self.fields, self.index.to_json()

        def fn(batches):
            from collections import Counter

            import pandas as pd

            from fabric_search._query.analysis import field_analyzers
            from fabric_search.indexes.models import SearchIndex
            index = SearchIndex.from_json(definition)
            analyzers = [(c, field_analyzers(index, index.field(c))[0]) for c in fields]

            def _text(v):
                return v if isinstance(v, str) else ""
            for pdf in batches:
                rows = []
                for i, row in enumerate(pdf["id"]):
                    toks = Counter(t for c, a in analyzers for t in a.terms(_text(pdf[c].iloc[i])))
                    rows.append((None, row, sum(toks.values())))
                    rows += [(t, row, n) for t, n in toks.items()]
                yield pd.DataFrame(rows, columns=["term", "id", "n"])

        cols = [F.col(f"`{self.store.id_col}`").cast("string").alias("id")]
        cols += [F.col(f"`{c}`").cast("string").alias(c) for c in fields]
        out = df.select(*cols).where("id IS NOT NULL").mapInPandas(fn, "term string, id string, n int").cache()
        return (out, out.where("term IS NOT NULL").select("term", "id", F.col("n").alias("tf")),
                out.where("term IS NULL").select("id", F.col("n").alias("doc_len")))

    def _at(self, version):
        return self.spark.read.format("delta").option("versionAsOf", int(version)).table(self.store.src)

    def _watermark(self):
        st = self.store
        if st.change_mode == "cdf":
            return str(st._source_version())
        if st.change_mode == "column":
            from pyspark.sql import functions as F
            v = st._source_df().agg(F.max(F.col(f"`{st.change_column}`"))).collect()[0][0]
            return None if v is None else str(v)
        return None

    def build(self) -> dict:
        """Build the keyword index from all current source rows."""
        wm = self._watermark()
        out, terms, docs = self._tokenize(self._at(wm) if self.store.change_mode == "cdf" else self.store._source_df())
        for df, table in ((terms.sortWithinPartitions("term"), self.terms_table), (docs, self.docs_table)):
            df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
        out.unpersist()
        self.spark.sql(f"OPTIMIZE {self.terms_table} ZORDER BY (term)")
        return self._write_state("build", wm)

    def refresh(self) -> dict:
        """Re-tokenize the rows changed since the last build or refresh. Builds the index when it does not
        exist yet, or when the searchable fields or their analyzers changed."""
        from pyspark.sql import functions as F
        st, prev = self.store, self.read_state()
        if prev is None or prev.get("analysis") != self.analysis or (
                st.change_mode != "antijoin" and prev.get("watermark") is None):
            return self.build()
        key = F.col(f"`{st.id_col}`").cast("string")
        ids = key.alias("id")
        if st.change_mode == "cdf":
            wm = str(st._source_version())
            if int(wm) <= int(prev["watermark"]):
                return prev
            now = self._at(wm)
            changed = (self.spark.read.format("delta").option("readChangeFeed", "true")
                       .option("startingVersion", int(prev["watermark"]) + 1).option("endingVersion", int(wm))
                       .table(st.src).select(ids).distinct())
        elif st.change_mode == "column":
            now, wm = st._source_df(), self._watermark()
            changed = now.where(F.col(f"`{st.change_column}`") > prev["watermark"]).select(ids).distinct()
        else:                       # new ids and ids that left the source; in-place updates are not detected
            now, wm = st._source_df(), None
            src, kw = now.select(ids).distinct(), self.spark.table(self.docs_table).select("id")
            changed = src.join(kw, "id", "left_anti").union(kw.join(src, "id", "left_anti"))
        changed = changed.localCheckpoint()        # the deletes below change the tables this plan reads
        n = changed.count()
        if n:
            view = "fvs_kw_" + self.analysis[:12]
            changed.createOrReplaceTempView(view)
            for t in (self.terms_table, self.docs_table):
                self.spark.sql(f"MERGE INTO {t} t USING {view} c ON t.id = c.id WHEN MATCHED THEN DELETE")
            rows = now.withColumn("_fvs_id", key).join(changed.withColumnRenamed("id", "_fvs_id"), "_fvs_id", "left_semi")
            out, terms, docs = self._tokenize(rows)
            terms.write.format("delta").mode("append").saveAsTable(self.terms_table)
            docs.write.format("delta").mode("append").saveAsTable(self.docs_table)
            out.unpersist()
            self.spark.catalog.dropTempView(view)
        return self._write_state("refresh", wm, changed_ids=int(n))

    def _write_state(self, action, wm, **extra) -> dict:
        n, avg = self.stats()
        state = {"action": action, "watermark": wm, "n_docs": n, "avg_len": avg, "text_fields": self.fields,
                 "analysis": self.analysis, "at": datetime.now(timezone.utc).isoformat(), **extra}
        self.spark.createDataFrame([(state["at"], json.dumps(state))], "at string, state string") \
            .write.format("delta").mode("append").saveAsTable(self.state_table)
        return state

    def read_state(self) -> Optional[dict]:
        if not self.spark.catalog.tableExists(self.state_table):
            return None
        r = self.spark.table(self.state_table).orderBy("at", ascending=False).limit(1).collect()
        return json.loads(r[0]["state"]) if r else None

    # ------------------------------------------------------------------ query
    def stats(self, visible=None):
        """(documents, average length), over the visible ids only when given."""
        from pyspark.sql import functions as F
        docs = self.spark.table(self.docs_table)
        if visible is not None:
            docs = docs.join(visible, "id", "left_semi")
        r = docs.agg(F.count("*").alias("n"), F.avg("doc_len").alias("avg")).collect()[0]
        return int(r["n"] or 0), float(r["avg"] or 0.0)

    def candidates(self, scoring: dict, needed, predicate: str, allowed=None, visible=None):
        """Data frame (id, score) of documents that pass the predicate over the array column `terms`.

        scoring: term -> boost. visible: ids the caller may read; document counts and average length are
        taken over these ids only, so scores do not reveal hidden documents."""
        from pyspark.sql import functions as F
        state = self.read_state()
        if state is None:
            raise RuntimeError("the keyword index is not built: run KeywordIndex.build()")
        if state.get("analysis") != self.analysis:
            raise RuntimeError("the searchable fields or analyzers changed: run KeywordIndex.refresh()")
        n, avg = (state["n_docs"], state["avg_len"]) if visible is None else self.stats(visible)
        hits = self.spark.table(self.terms_table).where(F.col("term").isin(sorted(set(scoring) | set(needed))))
        seen = hits if visible is None else hits.join(visible, "id", "left_semi")
        df = seen.groupBy("term").agg(F.count("*").alias("df"))
        boosts = self.spark.createDataFrame([(t, float(b)) for t, b in scoring.items()], "term string, boost double")
        if allowed is not None:
            hits = hits.join(allowed, "id", "left_semi")
        idf = F.log(F.lit(1.0) + (F.lit(float(n)) - F.col("df") + 0.5) / (F.col("df") + 0.5))
        score = F.col("boost") * idf * F.col("tf") * (BM25_K1 + 1) / (
            F.col("tf") + BM25_K1 * (1 - BM25_B + BM25_B * F.col("doc_len") / F.lit(max(avg, 1e-9))))
        return (hits.join(F.broadcast(df), "term").join(F.broadcast(boosts), "term", "left")
                .join(self.spark.table(self.docs_table), "id").withColumn("s", F.coalesce(score, F.lit(0.0)))
                .groupBy("id").agg(F.sum("s").alias("score"), F.collect_set("term").alias("terms"))
                .where("score > 0").where(predicate).select("id", "score"))
