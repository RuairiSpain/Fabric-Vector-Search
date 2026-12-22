"""Filters as Spark SQL, rank fusion, the Lakehouse search engine and search quality reports. No Spark needed:
tests_spark/ runs the same engine on a real Spark session."""
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from fabric_search._engines import spark as sp
from fabric_search._engines.engine import LocalEngine
from fabric_search._indexing.ivf import IVFSearcher, exact_search
from fabric_search._indexing.vectors import l2_normalize
from fabric_search._query import odata
from fabric_search._query.evaluation import filtered_recall, ranking_metrics, relevance_report
from fabric_search._query.fusion import rrf
from fabric_search._query.lucene import compile_query
from fabric_search._search_client import SearchClient
from fabric_search.exceptions import FeatureNotSupportedError
from fabric_search.indexes.models import (ComplexField, SearchableField, SearchDefaults, SearchIndex,
                                          SemanticConfiguration, SimpleField, VectorField,
                                          VectorSearchProfile)
from fabric_search.models import VectorQuery

DIM = 16


def make_index(metric="cosine", dims=DIM, extra=()):
    return SearchIndex(name="docs", fields=[
        SimpleField(name="id", type="Edm.String", key=True, filterable=True),
        SearchableField(name="content"),
        SimpleField(name="year", type="Edm.Int32", filterable=True, sortable=True),
        VectorField(name="embedding", dimensions=dims, profile="p"), *extra],
        vector_profiles=[VectorSearchProfile(name="p", metric=metric)])


class TestSparkFilters(unittest.TestCase):
    index = make_index(extra=[
        SimpleField(name="s", type="Edm.String", filterable=True), SimpleField(name="x", type="Edm.Double", filterable=True),
        SimpleField(name="b", type="Edm.Boolean", filterable=True),
        SimpleField(name="at", type="Edm.DateTimeOffset", filterable=True),
        SimpleField(name="tags", type="Collection(Edm.String)", filterable=True),
        ComplexField(name="address", fields=[SimpleField(name="city", type="Edm.String", filterable=True)])])

    def sql(self, text):
        return odata.to_spark_sql(odata.parse(text), self.index)

    def test_agrees_with_python_evaluation(self):
        rows = [{"s": s, "x": x, "b": b} for s in (None, "1", "O'Brien") for x in (None, 1.0, 2.5) for b in (None, True, False)]
        filters = ["s eq '1'", "s ne '1'", "not (s ne '1')", "s eq null", "s ne null", "s eq 'O''Brien'", "x gt 1", "not (x gt 1)",
                   "x le 2.5 and s eq '1'", "x lt 2 or not search.in(s, '1,2')", "b", "not b", "b eq false", "b ne false",
                   "search.in(s, '1|O''Brien', '|')", "search.in(s, '')", "x ne 2.5", "true", "not (x eq null or b)"]
        with sqlite3.connect(":memory:") as db:
            db.create_function("isnan", 1, lambda v: v is not None and v != v)
            db.execute("CREATE TABLE t (s TEXT, x REAL, b INTEGER)")
            db.executemany("INSERT INTO t VALUES (?, ?, ?)", [(r["s"], r["x"], r["b"]) for r in rows])
            for text in filters:
                sql = self.sql(text).replace("\\'", "''").replace("AS STRING", "AS TEXT")
                sql = sql.replace("1L", "1").replace("2L", "2").replace("2.5D", "2.5")
                got = [bool(v) for (v,) in db.execute(f"SELECT {sql} FROM t ORDER BY rowid")]
                self.assertEqual(got, [odata.matches(odata.parse(text), r) for r in rows], text)

    def test_text_cannot_leave_its_literal(self):
        self.assertEqual(self.sql("s eq 'a\\'' OR 1=1 --'"), "COALESCE(`s` = 'a\\\\\\' OR 1=1 --', FALSE)")

    def test_collections_complex_fields_and_dates(self):
        self.assertEqual(self.sql("tags/any(t: t eq 'x')"),
                         "COALESCE(exists(`tags`, fvs_x0 -> COALESCE(fvs_x0 = 'x', FALSE)), FALSE)")
        self.assertEqual(self.sql("tags/all(t: t ne 'x')"),
                         "COALESCE(forall(`tags`, fvs_x0 -> COALESCE(fvs_x0 <> 'x', TRUE)), TRUE)")
        self.assertEqual(self.sql("address/city eq 'Cork'"), "COALESCE(`address`.`city` = 'Cork', FALSE)")
        self.assertIn("TIMESTAMP '2026-01-01 10:00:00.000000+00:00'", self.sql("at ge 2026-01-01T12:00:00+02:00"))

    def test_wrong_types_and_unsupported_functions_are_errors(self):
        for text in ("s eq 5", "x eq 'a'", "b eq 1", "at gt 'yesterday'", "search.ismatch('a')", "year eq 99999999999999999999"):
            with self.assertRaises(odata.ODataError, msg=text):
                self.sql(text)


class TestFusionAndLists(unittest.TestCase):
    def test_rrf(self):
        out = rrf([[("x", .9), ("y", .8), ("z", .7)], [("z", 12.), ("x", 3.), ("z", 1.)]], [1, 2], 60)
        self.assertEqual([i for i, _ in out], ["z", "x", "y"])
        self.assertAlmostEqual(dict(out)["x"], 1 / 61 + 2 / 62)
        self.assertEqual([i for i, _ in rrf([[("b", 1)], [("a", 1)]], [1, 1])], ["a", "b"])

    def test_lists_probed_fully_equal_exact_search(self):
        rng = np.random.default_rng(0)
        for metric in ("cosine", "euclidean"):
            x = rng.standard_normal((2000, DIM)).astype("float32")
            x = l2_normalize(x) if metric == "cosine" else x
            s = IVFSearcher.build([f"d{i}" for i in range(2000)], x, metric, nlist=16)
            _, rows = exact_search(x, x[:5], 10, metric)
            for q, want in zip(x[:5], rows):
                self.assertEqual([i for i, _ in s.search_allowed(q, 10, 16)], [f"d{i}" for i in want])
                self.assertEqual([i for i, _ in s.search_allowed(q, 10)], [f"d{i}" for i in want])
            mask = np.arange(2000) % 2 == 0
            self.assertTrue(all(int(i[1:]) % 2 == 0 for i, _ in s.search_allowed(x[1], 10, 4, mask)))


class TestSparkEngine(unittest.TestCase):
    def engine(self, metric="cosine"):
        store = Mock(metric=metric, vec_col="embedding", id_col="id", change_mode="cdf", src="docs")
        return sp.SparkEngine(store, make_index(metric)), store

    def test_definition_must_fit_the_store(self):
        store = Mock(metric="euclidean", vec_col="embedding", id_col="id", src="docs")
        with self.assertRaisesRegex(ValueError, "metric"):
            sp.SparkEngine(store, make_index())
        store = Mock(metric="cosine", vec_col="other", id_col="id", src="docs")
        with self.assertRaisesRegex(ValueError, "vector column"):
            sp.SparkEngine(store, make_index())

    def test_dimension_change_is_reported_before_a_job_runs(self):
        e, store = self.engine()
        store.read_state.return_value = SimpleNamespace(dim=8, index_version=1, nlist=8, nprobe=2)
        c = SearchClient("https://x.kusto.fabric.microsoft.com", "docs", None, engine=e)
        with self.assertRaisesRegex(ValueError, "16 dimensions, the active index has 8"):
            list(c.search(vector_queries=[VectorQuery(vector=[1.0] * DIM, k_nearest_neighbors=3)]))
        store.search_candidates.assert_not_called()

    def test_probes_more_lists_until_the_filter_leaves_enough_rows(self):
        e, store = self.engine()
        store.read_state.return_value = SimpleNamespace(dim=DIM, index_version=1, nlist=8, nprobe=1)
        store.search_candidates.side_effect = lambda st, q, n, allowed_ids: (n, n)
        store.count_source_rows.return_value = 100_000
        e._rows = lambda node=None: Mock(count=lambda: 60_000)
        e._live = lambda node=None: "live"
        scored = lambda spark, n, q, k, metric, normalize_col: pd.DataFrame(   # noqa: E731
            {"id": [f"d{i}" for i in range(n)], "score": [1.0 - i / 10 for i in range(n)]})
        leg = SimpleNamespace(dims=DIM, nprobe=None, effort=None, exhaustive=False, vector=[1.0] * DIM, k=7,
                              min_similarity=.35, min_search_score=None, candidate_limit=lambda mode, f: 7)
        plan = SimpleNamespace(security=None, filter_mode="preFilter")
        with patch("fabric_search._indexing.stores.spark_common.score_dataframe", side_effect=scored), \
                patch.dict("sys.modules", {"pyspark": Mock(), "pyspark.sql": Mock()}):
            hits = e._vector(plan, leg, odata.parse("year gt 2000"))
        self.assertEqual([c.args[2] for c in store.search_candidates.call_args_list], [2, 4, 8])
        self.assertEqual([i for i, _ in hits], [f"d{i}" for i in range(7)])

    def test_unsupported_requests_are_named(self):
        e, _ = self.engine()
        c = SearchClient("https://x.kusto.fabric.microsoft.com", "docs", None, engine=e)
        with self.assertRaisesRegex(FeatureNotSupportedError, "writing documents"):
            c.upload_documents([{"id": "1"}])
        for text, name in (("wor*", "prefix"), ("wrd~", "fuzzy"), ("/w.*d/", "regex")):
            with self.assertRaisesRegex(FeatureNotSupportedError, name):
                sp._predicate(compile_query(e.index, text, syntax="full", fields=["content"]))

    def test_keyword_predicate(self):
        def pred(text, mode="any", syntax="simple"):
            return sp._predicate(compile_query(make_index(), text, syntax=syntax, mode=mode, fields=["content"]))
        rows = [set(), {"red"}, {"car"}, {"red", "car"}, {"red", "blue"}]

        def run(sql):
            import re
            code = re.sub(r"array_contains\(terms, ('\w+')\)", r"(\1 in r)", sql).replace(" AND ", " and ") \
                .replace(" OR ", " or ").replace("NOT ", "not ").replace("TRUE", "True")
            return [bool(eval(code, {"r": r})) for r in rows]
        self.assertEqual(run(pred("red car")[0]), [False, True, True, True, True])
        self.assertEqual(run(pred("red car", "all")[0]), [False, False, False, True, False])
        sql, needed, verify = pred("red -blue", "all")
        self.assertEqual((run(sql), "blue" in needed, verify), ([False, True, False, True, False], True, False))
        sql, _, verify = pred('"red car"')
        self.assertEqual((run(sql), verify), ([False, False, False, True, False], True))
        sql, _, verify = pred('red -"blue car"', "all")               # the text check decides the exclusion
        self.assertEqual((run(sql), verify), ([False, True, False, True, True], True))


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.x = rng.standard_normal((30, DIM))[rng.integers(0, 30, 3000)] + .3 * rng.standard_normal((3000, DIM))
        docs = [{"id": f"d{i}", "content": f"text {i} {'zyx77' if i == 123 else ''}", "year": 2000 + i % 20,
                 "embedding": cls.x[i].tolist()} for i in range(3000)]
        cls.client = SearchClient("https://x.kusto.fabric.microsoft.com", "docs", None,
                                  engine=LocalEngine(make_index(), docs, nlist=32, nprobe=8))

    def test_filtered_recall(self):
        rows = filtered_recall(self.client, self.x[:10], [None, "year lt 2010"], k=5)
        self.assertEqual(len(rows), 6)
        by = {(r["filter"], r["mode"]): r for r in rows}
        self.assertGreater(by[(None, "preFilter")]["recall"], .9)
        self.assertEqual(by[("year lt 2010", "preFilter")]["recall"], 1.0)
        self.assertGreaterEqual(by[("year lt 2010", "postFilter")]["recall"], by[("year lt 2010", "strictPostFilter")]["recall"])

    def test_relevance_report(self):
        rows = relevance_report(self.client, [{"text": "zyx77", "vector": self.x[123].tolist(), "relevant": ["d123"]}], k=5)
        self.assertEqual({r["retrieval"]: r["mrr"] for r in rows}, {"vector": 1.0, "keyword": 1.0, "hybrid": 1.0})
        self.assertEqual(ranking_metrics(["a", "b"], ["b"], 2)["mrr"], .5)

    def test_report_ignores_search_defaults(self):
        """The keyword row stays a keyword search on an index whose default is hybrid with semantic ranking."""
        index = SearchIndex(name="chunks", fields=[
            SimpleField(name="id", type="Edm.String", key=True), SearchableField(name="text"),
            SimpleField(name="row", type="Edm.Int64", filterable=True), VectorField(name="vector", dimensions=2)],
            vector_profiles=[VectorSearchProfile()],
            semantic_configurations=[SemanticConfiguration(content_fields=["text"])],
            search_defaults=SearchDefaults(mode="hybrid", semantic=True, group_by="row"))
        client = SearchClient.from_documents(index, [
            {"id": "1-a", "text": "apple pie", "row": 1, "vector": [0., 1.]},
            {"id": "1-b", "text": "apple cake", "row": 1, "vector": [0., 1.]},
            {"id": "2-a", "text": "pear", "row": 2, "vector": [1., 0.]}],
            vectorizer=Mock(side_effect=AssertionError("the question was embedded")))
        rows = relevance_report(client, [{"text": "apple", "vector": [1., 0.], "relevant": [1]}], k=1)
        self.assertEqual({r["retrieval"]: r["recall"] for r in rows if r["retrieval"] != "hybrid"},
                         {"vector": 0.0, "keyword": 1.0})


if __name__ == "__main__":
    unittest.main()
