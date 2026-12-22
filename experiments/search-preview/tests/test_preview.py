"""Tests for fabric_vecsearch.preview (pure Python: run anywhere, no Spark / Kusto needed).

    python -m pytest -q experiments/search-preview/tests      or
    python experiments/search-preview/tests/test_preview.py
Set FVS_TEST_INSTALLED=1 to test the installed wheel instead of the source tree.
"""
import math
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if not os.environ.get("FVS_TEST_INSTALLED"):
    sys.path.insert(0, os.path.join(HERE, "..", "python"))
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fabric_vecsearch.preview import (BM25Params, CallableReranker, CallableVectorizer, FilterError,
                                          HashingVectorizer, MemoryBackend, SearchClient, SearchProfile,
                                          SearchRequest, VectorQuery, VectorizerError, field, parse_filter, rrf)
    from fabric_vecsearch.preview.filters import to_kql, to_odata, to_pandas_mask, to_spark_sql
    from fabric_vecsearch.preview.text import BM25Index, bm25_idf, query_terms, tokenize
    from fabric_vecsearch.preview.backends import eventhouse as ehb
    from fabric_vecsearch.preview.rerankers import AzureOpenAIChatReranker
    from fabric_vecsearch.preview.validation import filtered_recall, relevance_report
    from fabric_vecindex.kql import KqlNames

TOPICS = ["finance", "football", "cooking", "travel", "astronomy", "medicine", "music", "gardening"]
WORDS = {t: [f"{t}{i}" for i in range(12)] for t in TOPICS}


def corpus(n=6000, d=48, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((len(TOPICS) * 6, d)).astype("float32")
    sub = rng.integers(0, len(centers), n)
    topic = sub % len(TOPICS)
    x = centers[sub] + 0.45 * rng.standard_normal((n, d)).astype("float32")
    texts = []
    for i in range(n):
        t = TOPICS[topic[i]]
        w = list(rng.choice(WORDS[t], 6)) + [t] + list(rng.choice(sum(WORDS.values(), []), 2))
        texts.append(" ".join(w))
    texts[123] += " zyxcode77"                          # a rare token: keyword search must find it
    meta = pd.DataFrame({
        "id": [f"doc{i}" for i in range(n)],
        "category": [TOPICS[t] for t in topic],
        "year": rng.integers(2015, 2027, n),
        "region": rng.choice(["emea", "apac", "amer"], n),
        "rating": np.round(rng.uniform(0, 5, n), 2),
        "author": np.where(rng.random(n) < 0.1, None, rng.choice(["ana", "bo", "cy"], n)),
        "content": texts,
    })
    return meta, x


class TestFilters(unittest.TestCase):
    def test_parse_and_round_trip(self):
        e = parse_filter("category eq 'news' and (year ge 2024 or not search.in(region, 'emea, apac'))")
        self.assertEqual(parse_filter(to_odata(e)), e)
        self.assertEqual(e.fields(), {"category", "year", "region"})

    def test_builder_equals_parser(self):
        b = (field("category") == "news") & ((field("year") >= 2024) | ~field("region").isin(["emea", "apac"]))
        self.assertEqual(b, parse_filter("category eq 'news' and (year ge 2024 or not search.in(region, 'emea,apac'))"))

    def test_quotes_are_escaped_not_injected(self):
        e = parse_filter("author eq 'O''Brien'")
        self.assertEqual(e.value, "O'Brien")
        self.assertIn("'O\\'Brien'", to_spark_sql(e))
        self.assertIn('"O\'Brien"', to_kql(e))
        k = to_kql(field("author") == 'x" or 1==1 //')
        self.assertEqual(k, 'coalesce((author == "x\\" or 1==1 //"), false)')

    def test_bad_field_names_rejected(self):
        for bad in ["a;drop", "1abc", "a b", "x`y"]:
            with self.assertRaises(FilterError):
                field(bad)
        with self.assertRaises(FilterError):
            parse_filter("year ge")
        with self.assertRaises(FilterError):
            parse_filter("year gte 3")

    def test_pandas_semantics(self):
        df = pd.DataFrame({"a": [1, 2, None, 4], "s": ["x", None, "y", "x"]})
        m = to_pandas_mask(parse_filter("a gt 1"), df).tolist()
        self.assertEqual(m, [False, True, False, True])          # null > 1 is false
        self.assertEqual(to_pandas_mask(parse_filter("s ne 'x'"), df).tolist(), [False, True, True, False])
        self.assertEqual(to_pandas_mask(parse_filter("s eq null"), df).tolist(), [False, True, False, False])
        self.assertEqual(to_pandas_mask(parse_filter("search.in(s, 'x|y', '|')"), df).tolist(), [True, False, True, True])

    def test_datetime_filter(self):
        df = pd.DataFrame({"ts": pd.to_datetime(["2025-06-01", "2026-06-01"], utc=True)})
        self.assertEqual(to_pandas_mask(parse_filter("ts ge 2026-01-01T00:00:00Z"), df).tolist(), [False, True])

    def test_nullable_predicates_agree_with_sql_under_negation(self):
        import sqlite3
        rows = [(None, None), (1, "1"), (2, "2"), (3, "3")]
        df = pd.DataFrame(rows, columns=["x", "s"])
        with sqlite3.connect(":memory:") as sql:
            sql.execute("CREATE TABLE fixture (x INTEGER, s TEXT)")
            sql.executemany("INSERT INTO fixture VALUES (?, ?)", rows)
            for text, expected in [
                ("not search.in(s, '1,2')", [True, False, False, True]),
                ("not (x gt 1)", [True, True, False, False]),
                ("not (x eq 2 or x eq null)", [False, True, False, True]),
                ("not (x ne 2)", [False, False, True, False]),
            ]:
                expr = parse_filter(text)
                self.assertEqual(to_pandas_mask(expr, df).tolist(), expected)
                got = sql.execute(f"SELECT {to_spark_sql(expr)} FROM fixture").fetchall()
                self.assertEqual([v for (v,) in got], expected)


class TestTextAndFusion(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("The Café's SKU-123, and naïve_text!"), ["café's", "sku-123", "naïve", "text"])
        self.assertEqual(query_terms("a b b c the"), ["b", "c"])

    def test_bm25_matches_hand_calculation(self):
        docs = ["apple banana", "apple apple cherry", "banana"]
        idx = BM25Index.build(docs, stop_words=None)
        s = idx.score(["apple"])
        avg = (2 + 3 + 1) / 3
        idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
        p = BM25Params()
        want0 = idf * 1 * (p.k1 + 1) / (1 + p.k1 * (1 - p.b + p.b * 2 / avg))
        want1 = idf * 2 * (p.k1 + 1) / (2 + p.k1 * (1 - p.b + p.b * 3 / avg))
        self.assertAlmostEqual(s[0], want0, places=9)
        self.assertAlmostEqual(s[1], want1, places=9)
        self.assertNotIn(2, s)
        self.assertGreater(bm25_idf(1000, 1), bm25_idf(1000, 500))

    def test_rrf(self):
        a = pd.DataFrame({"id": ["x", "y", "z"], "score": [0.9, 0.8, 0.7]})
        b = pd.DataFrame({"id": ["z", "x"], "score": [12.0, 3.0]})
        out = rrf([a, b], [1.0, 2.0], ["vec", "text"], 60)
        got = dict(zip(out["id"], out["score"]))
        self.assertAlmostEqual(got["x"], 1 / 61 + 2 / 62)
        self.assertAlmostEqual(got["z"], 1 / 63 + 2 / 61)
        self.assertAlmostEqual(got["y"], 1 / 62)
        self.assertEqual(out["id"].tolist(), ["z", "x", "y"])
        self.assertEqual(int(out.set_index("id").loc["y", "vec_rank"]), 2)
        self.assertTrue(math.isnan(out.set_index("id").loc["y", "text_rank"]))


class TestClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.x = corpus()
        cls.backend = MemoryBackend(cls.meta["id"], cls.x, cls.meta, nlist=64, nprobe=8, text_fields=["content"])
        cls.profile = SearchProfile(
            text_fields=["content"],
            filterable_fields={"category": "string", "year": "int", "region": "string", "rating": "float",
                               "author": "string"},
            retrievable_fields=["category", "year", "region", "rating", "author", "content"])
        cls.client = SearchClient(cls.backend, cls.profile)
        rng = np.random.default_rng(5)
        cls.queries = cls.x[rng.choice(len(cls.x), 40, replace=False)] + 0.1 * rng.standard_normal((40, 48)).astype("float32")

    def vq(self, q, **kw):
        return [VectorQuery(vector=q, **kw)]

    def test_unfiltered_ivf_recall(self):
        rec = []
        for q in self.queries:
            a = set(self.client.search(vector_queries=self.vq(q, k_nearest=10, effort="accurate"), top=10).ids())
            e = set(self.client.search(vector_queries=self.vq(q, k_nearest=10, exhaustive=True), top=10).ids())
            rec.append(len(a & e) / 10)
        self.assertGreater(np.mean(rec), 0.9)

    def test_prefilter_all_results_pass_filter_and_recall_high(self):
        flt = "region eq 'emea' and year ge 2018"
        self.client.profile.filters.exact_max_rows = 10        # 6k-row corpus: force the IVF path
        try:
            rep = filtered_recall(self.client, self.queries[:20], [flt], k=10)
        finally:
            self.client.profile.filters.exact_max_rows = 20_000
        r = rep.set_index("mode")
        print("\n", rep.to_string())
        self.assertGreater(r.loc["preFilter", "recall@10"], 0.9)
        self.assertEqual(r.loc["preFilter", "strategy"], "ivf-prefilter")
        self.assertGreaterEqual(r.loc["preFilter", "recall@10"], r.loc["strictPostFilter", "recall@10"])
        r = self.client.search(vector_queries=self.vq(self.queries[0]), filter=flt, top=10, select=["region", "year"])
        self.assertEqual(len(r), 10)
        self.assertTrue((r.results["region"] == "emea").all() and (r.results["year"] >= 2018).all())

    def test_selective_filter_goes_exact(self):
        flt = "category eq 'music' and year eq 2020 and region eq 'apac'"
        r = self.client.search(vector_queries=self.vq(self.queries[0], k_nearest=10), filter=flt, top=10, debug=True)
        self.assertEqual(r.debug["vector_queries"][0]["strategy"], "exact-filtered")
        e = self.client.search(vector_queries=self.vq(self.queries[0], k_nearest=10, exhaustive=True), filter=flt, top=10)
        self.assertEqual(r.ids(), e.ids())

    def test_adaptive_nprobe_boost(self):
        self.client.profile.filters.exact_max_rows = 10        # force the IVF path for a ~33% filter
        try:
            r = self.client.search(vector_queries=self.vq(self.queries[1]), filter="region eq 'amer'", top=10, debug=True)
            info = r.debug["vector_queries"][0]
            self.assertEqual(info["strategy"], "ivf-prefilter")
            self.assertGreater(info["nprobe"], self.backend.nprobe)      # 1/sqrt(0.33) ~ 1.7x
        finally:
            self.client.profile.filters.exact_max_rows = 20_000

    def test_post_filter_modes(self):
        flt = "category eq 'finance'"
        q = self.x[self.meta.index[self.meta["category"] == "cooking"][0]]   # query from another topic
        strict = self.client.search(vector_queries=self.vq(q, k_nearest=10), filter=flt, filter_mode="strictPostFilter", top=10)
        post = self.client.search(vector_queries=self.vq(q, k_nearest=10), filter=flt, filter_mode="postFilter", top=10)
        pre = self.client.search(vector_queries=self.vq(q, k_nearest=10), filter=flt, filter_mode="preFilter", top=10)
        self.assertLessEqual(len(strict), len(post))
        self.assertLessEqual(len(post), len(pre))
        self.assertEqual(len(pre), 10)
        for r in (strict, post, pre):
            if len(r):
                got = self.meta.set_index("id").loc[r.ids(), "category"]
                self.assertTrue((got == "finance").all())

    def test_empty_filter(self):
        r = self.client.search(vector_queries=self.vq(self.queries[0]), filter="year gt 3000", top=5,
                               include_total_count=True, debug=True)
        self.assertEqual(len(r), 0)
        self.assertEqual(r.total_count, 0)
        self.assertEqual(r.debug["vector_queries"][0]["strategy"], "empty")

    def test_threshold_paging_select_count(self):
        q = self.queries[2]
        full = self.client.search(vector_queries=self.vq(q, k_nearest=30), top=30)
        p1 = self.client.search(vector_queries=self.vq(q, k_nearest=30), top=10, skip=0)
        p2 = self.client.search(vector_queries=self.vq(q, k_nearest=30), top=10, skip=10)
        self.assertEqual(p1.ids() + p2.ids(), full.ids()[:20])
        self.assertEqual(p2.results["rank"].tolist(), list(range(11, 21)))
        cut = float(full.results["score"].iloc[5])
        th = self.client.search(vector_queries=self.vq(q, k_nearest=30, min_score=cut), top=30)
        self.assertEqual(th.ids(), full.ids()[:len(th)])
        self.assertTrue((th.results["score"] >= cut).all())
        s = self.client.search(vector_queries=self.vq(q), top=3, select=["category", "content"],
                               include_total_count=True)
        self.assertEqual(list(s.results.columns[-2:]), ["category", "content"])
        self.assertEqual(s.total_count, len(self.meta))

    def test_profile_guards(self):
        with self.assertRaises(FilterError):
            self.client.search(vector_queries=self.vq(self.queries[0]), filter="content eq 'x'")
        with self.assertRaises(ValueError):
            self.client.search(vector_queries=self.vq(self.queries[0]), select=["secret"])
        with self.assertRaises(ValueError):
            self.client.search(vector_queries=self.vq(self.queries[0]), top=5000)
        with self.assertRaises(ValueError):
            self.client.search(vector_queries=self.vq(np.zeros(48, "float32")))
        with self.assertRaises(ValueError):
            self.client.search(vector_queries=self.vq(np.ones(12, "float32")))

    def test_keyword_and_hybrid(self):
        kw = self.client.search(search="zyxcode77", top=5)
        self.assertEqual(kw.ids()[0], "doc123")
        q = self.queries[3]
        hy = self.client.search(search="zyxcode77", vector_queries=self.vq(q), top=10, debug=True)
        self.assertIn("doc123", hy.ids())
        self.assertTrue(hy.debug["scoring"].startswith("rrf"))
        self.assertIn("vector0_rank", hy.results.columns)
        self.assertIn("text_rank", hy.results.columns)
        vec_only = self.client.search(vector_queries=self.vq(q), top=10)
        self.assertNotIn("doc123", vec_only.ids())
        f = self.client.search(search="zyxcode77", filter="category ne '%s'" % self.meta.loc[123, "category"], top=5)
        self.assertNotIn("doc123", f.ids())

    def test_vectorizer_and_compat(self):
        from test_sdk import sdk_profile
        hv = HashingVectorizer(48)
        with sdk_profile("1"):
            c = SearchClient(self.backend, self.profile, vectorizer=hv)
        r = c.search(vector_queries=[VectorQuery(text="finance3 finance7")], top=5)
        self.assertEqual(len(r), 5)
        with self.assertRaises(VectorizerError):
            SearchClient(self.backend, self.profile, vectorizer=HashingVectorizer(32))
        prof = SearchProfile(text_fields=["content"], vectorizer=hv.spec)
        with self.assertRaises(VectorizerError):
            SearchClient(self.backend, prof, vectorizer=CallableVectorizer(hv.embed, "other-model", 48))
        with self.assertRaises(ValueError):
            self.client.search(vector_queries=[VectorQuery(text="needs a vectorizer")])

    def test_rerank(self):
        from test_sdk import sdk_profile
        def fake(query, docs):                       # prefer docs that mention 'gardening'
            return [4.0 if "gardening" in d else 0.0 for d in docs]
        with sdk_profile("1"):
            c = SearchClient(self.backend, self.profile, reranker=CallableReranker(fake))
        q = self.queries[4]
        r = c.search(search="gardening", vector_queries=self.vq(q), top=10, rerank=True, debug=True)
        head = r.results["reranker_score"].tolist()
        self.assertEqual(head, sorted(head, reverse=True))
        self.assertEqual(r.debug["rerank"]["window"], 50)
        t = c.search(search="gardening", vector_queries=self.vq(q), top=50, rerank=True, min_reranker_score=3)
        self.assertTrue((t.results["reranker_score"] >= 3).all())
        with self.assertRaises(ValueError):
            self.client.search(search="x", rerank=True)

    def test_relevance_report(self):
        items = [{"text": "zyxcode77", "vector": self.x[123], "relevant": ["doc123"]}]
        rep = relevance_report(self.client, items, k=5)
        self.assertEqual(set(rep["retrieval"]), {"vector", "keyword", "hybrid"})
        self.assertEqual(float(rep.set_index("retrieval").loc["keyword", "MRR"]), 1.0)

    def test_relevance_report_checks_captured_rerank_profile_before_any_retrieval(self):
        from unittest.mock import patch
        from test_sdk import sdk_profile, PreviewFeatureNotAvailable

        reranker = CallableReranker(lambda query, docs: [1.0] * len(docs))
        items = [{"text": "zyxcode77", "vector": self.x[123], "relevant": ["doc123"]}]
        with sdk_profile():
            off = SearchClient(self.backend, self.profile, reranker=reranker)
        with sdk_profile("1"), patch.object(off, "search", wraps=off.search) as search:
            with self.assertRaisesRegex(PreviewFeatureNotAvailable, "semantic_reranking"):
                relevance_report(off, items, k=5, with_rerank=True)
            search.assert_not_called()
            on = SearchClient(self.backend, self.profile, reranker=reranker)
        with sdk_profile():
            result = relevance_report(on, items, k=5, with_rerank=True)
        self.assertIn("hybrid+rerank", set(result["retrieval"]))

    def test_profile_persistence(self):
        p = SearchProfile(text_fields=["content"], filterable_fields={"year": "int"},
                          vectorizer=HashingVectorizer(48).spec)
        p.filters.min_selectivity = 0.05
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x", "docs.profile.json")
            p.save(path)
            q = SearchProfile.load(path)
        self.assertEqual(q, p)
        with self.assertRaises(ValueError):
            SearchProfile(filterable_fields={"year": "integer"})


class TestLakehouseAnn(unittest.TestCase):
    def test_public_client_uses_current_width_after_rebuild(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from fabric_vecsearch.preview.backends.lakehouse import LakehouseSearchBackend

        spark, store = object(), Mock(metric="cosine")
        current = SimpleNamespace(dim=2, index_version=1, nlist=8, nprobe=2, metric="cosine")
        store.read_state.side_effect = lambda: current

        def candidates(state, query, probes, *, allowed_ids):
            self.assertIs(state, current)
            self.assertEqual(len(query), current.dim)
            return f"v{state.index_version}", probes

        store.search_candidates.side_effect = candidates
        client = SearchClient(LakehouseSearchBackend(spark, store))
        with patch("fabric_vecindex.stores.spark_common.score_dataframe",
                   side_effect=lambda spark, cand, *args, **kwargs:
                   pd.DataFrame({"id": [cand], "score": [1.0]})):
            self.assertEqual(client.search(vector_queries=[VectorQuery(vector=[1., 0.])], top=1).ids(), ["v1"])
            current = SimpleNamespace(dim=3, index_version=2, nlist=16, nprobe=4, metric="cosine")
            self.assertEqual(client.search(vector_queries=[VectorQuery(vector=[1., 0., 0.])], top=1).ids(), ["v2"])
            store.search_candidates.reset_mock()
            with self.assertRaisesRegex(ValueError, "query vector has 2 dimensions, index has 3"):
                client.search(vector_queries=[VectorQuery(vector=[1., 0.])], top=1)
            store.search_candidates.assert_not_called()

    def test_uses_core_candidate_interface_before_scoring(self):
        from unittest.mock import Mock, patch
        from fabric_vecsearch.preview.backends.lakehouse import LakehouseSearchBackend
        spark, store = object(), Mock(metric="cosine")
        query, filtered, candidates = np.array([1., 0.]), object(), object()
        store.search_candidates.return_value = (candidates, 2)
        backend = LakehouseSearchBackend(spark, store)
        backend._allowed = Mock(return_value=filtered)
        flt = parse_filter("region eq 'emea'")
        with patch("fabric_vecindex.stores.spark_common.score_dataframe",
                   return_value=pd.DataFrame({"id": ["current"], "score": [1.0]})) as score:
            hits, info = backend.vector_search(query, 1, 2, flt, False)
        backend._allowed.assert_called_once_with(flt)
        store.search_candidates.assert_called_once_with(store.read_state.return_value, query, 2, allowed_ids=filtered)
        score.assert_called_once_with(spark, candidates, query, 1, "cosine", normalize_col="_norm")
        self.assertEqual((hits["id"].tolist(), info["probes"]), (["current"], 2))


class TestGeneratedKql(unittest.TestCase):
    def setUp(self):
        self.n = KqlNames("Docs", "doc_id", "embedding")

    def test_ivf_query_shape(self):
        q = ehb.ivf_query(self.n, 3, np.ones(4, "float32") / 2, 10, 16, "2026-12-01T00:00:00.000000Z",
                          to_kql(parse_filter("region eq 'emea'")))
        self.assertIn("Docs_VecCentroids_v3", q)
        self.assertIn("sort by s desc, cluster_id asc | take 16", q)
        self.assertIn('let eligible = fvs_source | where coalesce((region == "emea"), false)', q)
        self.assertIn("let tail = eligible | where isnull(revision) or revision > datetime(2026-12-01T00:00:00.000000Z)", q)
        indexed = next(line for line in q.splitlines() if line.startswith("let indexed"))
        self.assertLess(indexed.index("on id, revision"), indexed.index("extend score"))
        self.assertLess(indexed.index("extend score"), indexed.index("sort by score desc, id asc | take 10"))
        self.assertTrue(q.rstrip().endswith("| project id, score"))

    def test_notebook_current_filter_membership_and_ties_precede_k_one(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        # The older high scorer had been eligible; the current revision moved out.
        revisions = [("stale", 1, "emea", [1, 0]), ("stale", 3, "us", [1, 0]),
                     ("z", 2, "emea", [0, 1]), ("a", 2, "emea", [0, -1])]
        current = {r[0]: r for r in sorted(revisions, key=lambda r: r[1])}
        oracle = sorted((r for r in current.values() if r[2] == "emea"),
                        key=lambda r: (-r[3][0], r[0]))[:1]

        def respond(csl):
            self.assertLess(csl.index("let fvs_source = fvs_current | where fvs_rev_valid"),
                            csl.index('region == "emea"'))
            self.assertLess(csl.index('region == "emea"'), csl.index("array_length(todynamic(embedding))"))
            self.assertIn("sort by score desc, id asc | take 1", csl)
            if "let indexed" in csl:
                self.assertIn("on id, revision", csl)
            return [{"id": r[0], "score": float(r[3][0])} for r in oracle]

        store = Mock(names=self.n, metric="cosine")
        store.names = self.n
        store.read_state.return_value = SimpleNamespace(index_version=3, nprobe=2, dim=2, metric="cosine",
                                                        watermark="2026-12-01T00:00:00Z")
        store.query.side_effect = respond
        backend = ehb.EventhouseSearchBackend(store)
        for exact in (False, True):
            result, _ = backend.vector_search(np.asarray([1., 0.]), 1, 2, parse_filter("region eq 'emea'"), exact)
            self.assertEqual(result["id"].tolist(), ["a"])

    def test_notebook_incompatible_generation_blocks_ranked_query(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        store = Mock(metric="cosine")
        store.names = self.n
        store.query.return_value = [{"id": "a", "score": 1.0}]
        backend = ehb.EventhouseSearchBackend(store)
        query = np.array([1., 0.])
        for dim, metric in ((3, "cosine"), (2, "euclidean")):
            with self.subTest(dim=dim, metric=metric):
                store.query.reset_mock()
                store.read_state.return_value = SimpleNamespace(index_version=3, nprobe=2, dim=dim, metric=metric,
                                                                watermark="2026-12-01T00:00:00Z")
                with self.assertRaisesRegex(ValueError, "generation dimension or metric"):
                    backend.vector_search(query, 1, 2, None, exact=False)
                store.query.assert_not_called()
                result, info = backend.vector_search(query, 1, 2, None, exact=True)
                self.assertEqual((result["id"].tolist(), info["path"]), (["a"], "exact"))
                self.assertNotIn("VecCentroids", store.query.call_args.args[0])
                self.assertNotIn("VecIndex_v", store.query.call_args.args[0])

    def test_public_notebook_routes_only_indexed_requests_through_generation_check(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        def respond(csl):
            self.assertNotIn("VecCentroids", csl)
            self.assertNotIn("VecIndex_v", csl)
            if "project term, df = Count" in csl:
                return [{"term": "alpha", "df": 1}]
            if "summarize avg_len" in csl:
                return [{"avg_len": 1.0}]
            if csl.endswith("fvs_source | count"):
                return [{"Count": 1}]
            if "lookup kind=inner idf" in csl:
                return [{"id": "keyword", "score": 0.5}]
            self.assertIn("series_cosine_similarity", csl)
            self.assertIn("array_length(todynamic(embedding)) == 2", csl)
            return [{"id": "exact", "score": 1.0}]

        for dim, metric in ((2, "euclidean"), (3, "cosine")):
            with self.subTest(dim=dim, metric=metric):
                store = Mock(metric="cosine")
                store.names = self.n
                store.read_state.return_value = SimpleNamespace(
                    index_version=3, nlist=8, nprobe=2, dim=dim, metric=metric, watermark="2026-12-01T00:00:00Z")
                store.query.side_effect = respond
                client = SearchClient(ehb.EventhouseSearchBackend(store, text_fields=["title"]),
                                      vectorizer=CallableVectorizer(lambda texts: [[1., 0.]] * len(texts), "test", 2))
                store.read_state.assert_called_once()
                store.query.assert_not_called()

                keyword = client.search(search="alpha", top=1)
                self.assertEqual(keyword.ids(), ["keyword"])
                exact = client.search(vector_queries=[VectorQuery(vector=[1., 0.], exhaustive=True)], top=1)
                self.assertEqual(exact.ids(), ["exact"])
                store.read_state.assert_called_once()  # only the eager integrity read

                store.query.reset_mock()
                store.read_state.reset_mock()
                with self.assertRaisesRegex(ValueError, "generation dimension or metric"):
                    client.search(vector_queries=[VectorQuery(vector=[1., 0.])], top=1)
                self.assertGreaterEqual(store.read_state.call_count, 1)
                store.query.assert_not_called()

    def test_public_notebook_preserves_eager_state_integrity_errors(self):
        from unittest.mock import Mock
        from fabric_vecindex.stores.base import StaleStateError

        store = Mock(metric="cosine")
        store.names = self.n
        store.read_state.side_effect = StaleStateError("ambiguous latest Eventhouse active state")
        with self.assertRaisesRegex(StaleStateError, "ambiguous latest"):
            SearchClient(ehb.EventhouseSearchBackend(store, text_fields=["title"]))
        store.query.assert_not_called()

    def test_public_notebook_checks_empty_watermark_state_before_exact_fallback(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        def respond(csl):
            self.assertNotIn("VecCentroids", csl)
            self.assertNotIn("VecIndex_v", csl)
            self.assertIn("series_cosine_similarity", csl)
            self.assertIn("array_length(todynamic(embedding)) == 2", csl)
            return [{"id": "exact", "score": 1.0}]

        store = Mock(metric="cosine")
        store.names = self.n
        store.query.side_effect = respond
        generation = dict(index_version=3, nlist=8, nprobe=2, dim=2, metric="cosine")
        store.read_state.return_value = SimpleNamespace(**generation, watermark=None)
        client = SearchClient(ehb.EventhouseSearchBackend(store))
        for watermark in (None, ""):
            for override in ({"dim": 3}, {"metric": "euclidean"}, {}):
                with self.subTest(watermark=watermark, override=override):
                    store.read_state.return_value = SimpleNamespace(**(generation | override), watermark=watermark)
                    store.query.reset_mock()
                    if override:
                        with self.assertRaisesRegex(ValueError, "generation dimension or metric"):
                            client.search(vector_queries=[VectorQuery(vector=[1., 0.])], top=1)
                        store.query.assert_not_called()
                        exact = client.search(vector_queries=[VectorQuery(vector=[1., 0.], exhaustive=True)], top=1)
                        self.assertEqual(exact.ids(), ["exact"])
                        store.query.assert_called_once()
                    else:
                        result = client.search(vector_queries=[VectorQuery(vector=[1., 0.])], top=1, debug=True)
                        self.assertEqual((result.ids(), result.debug["vector_queries"][0]["path"]), (["exact"], "exact"))
                        store.query.assert_called_once()
        store.read_state.return_value = None
        result = SearchClient(ehb.EventhouseSearchBackend(store)).search(
            vector_queries=[VectorQuery(vector=[1., 0.])], top=1, debug=True)
        self.assertEqual((result.ids(), result.debug["vector_queries"][0]["path"]), (["exact"], "exact"))

    def _notebook_oracle(self, rows):
        """Fake Eventhouse answers from (id, region, score) rows; records every query."""
        import re

        seen = []

        def respond(csl):
            seen.append(csl)
            self.assertNotIn("VecCentroids", csl)
            self.assertNotIn("VecIndex_v", csl)
            emea = 'region == "emea"' in csl
            if csl.endswith("| count"):
                return [{"Count": sum(1 for r in rows if not emea or r[1] == "emea")}]
            if "series_cosine_similarity" in csl:
                take = int(re.search(r"\| take (\d+)$", csl).group(1))
                ranked = sorted((r for r in rows if not emea or r[1] == "emea"), key=lambda r: (-r[2], r[0]))
                return [{"id": r[0], "score": r[2]} for r in ranked[:take]]
            self.assertTrue(emea)
            ids = set(re.findall(r'"([^"]+)"', re.search(r"\) in \(([^)]*)\)", csl).group(1)))
            return [{"id": r[0]} for r in rows if r[0] in ids and r[1] == "emea"]
        return respond, seen

    def test_public_notebook_checks_generation_before_adaptive_exact_routing(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from fabric_vecsearch.preview.profile import FilterTuning

        rows = [("u1", "us", 0.99), ("e1", "emea", 0.97), ("e2", "emea", 0.5)]
        respond, seen = self._notebook_oracle(rows)
        good = dict(index_version=3, nlist=8, nprobe=2, dim=2, metric="cosine")
        store = Mock(metric="cosine")
        store.names = self.n
        store.query.side_effect = respond
        store.read_state.return_value = SimpleNamespace(**good, watermark=None)
        adaptive = FilterTuning(exact_max_rows=20_000, min_selectivity=0.01)
        client = SearchClient(ehb.EventhouseSearchBackend(store, text_fields=["title"]),
                              SearchProfile(filterable_fields={"region": "string"}, filters=adaptive))
        emea = "region eq 'emea'"
        routes = [dict(filter=emea, filter_mode=m) for m in ("preFilter", "postFilter", "strictPostFilter")]
        for watermark in (None, "", "2026-12-01T00:00:00Z"):
            for override in ({"dim": 3}, {"metric": "euclidean"}):
                for route in routes + [{}]:
                    with self.subTest(watermark=watermark, override=override, route=route):
                        store.read_state.return_value = SimpleNamespace(**(good | override), watermark=watermark)
                        seen.clear()
                        with self.assertRaisesRegex(ValueError, "generation dimension or metric"):
                            client.search(vector_queries=[VectorQuery(vector=[1., 0.])], top=2, **route)
                        self.assertEqual(seen, [])  # no count, exact, ranking or sidecar query
                        exhaustive = client.search(vector_queries=[VectorQuery(vector=[1., 0.], exhaustive=True)],
                                                   top=2, **route)
                        self.assertEqual(exhaustive.ids(), ["e1", "e2"] if route else ["u1", "e1"])
        # A compatible empty-watermark state still takes the adaptive exact route.
        store.read_state.return_value = SimpleNamespace(**good, watermark="")
        result = client.search(vector_queries=[VectorQuery(vector=[1., 0.])], top=2, filter=emea, debug=True)
        self.assertEqual((result.ids(), result.debug["vector_queries"][0]["strategy"]), (["e1", "e2"], "exact-filtered"))
        # The indexed route rechecks state that changed after planning began.
        client.profile.filters = FilterTuning(exact_max_rows=0, min_selectivity=0.0)
        states = iter([SimpleNamespace(**good, watermark=""), SimpleNamespace(**(good | {"dim": 3}), watermark="")])
        store.read_state.side_effect = lambda: next(states)
        seen.clear()
        with self.assertRaisesRegex(ValueError, "generation dimension or metric"):
            client.search(vector_queries=[VectorQuery(vector=[1., 0.])], top=2, filter="region eq 'us'")
        self.assertFalse(any("series_cosine_similarity" in csl for csl in seen))

    def test_public_notebook_no_generation_fallback_keeps_filter_mode(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        # Five non-matching rows outrank e1 and e2; the filter mode decides whether they matter.
        rows = [("u1", "us", 0.99), ("u2", "us", 0.98), ("e1", "emea", 0.97)]
        rows += [(f"u{i}", "us", 0.9 - i / 100) for i in range(3, 10)] + [("e2", "emea", 0.5), ("e3", "emea", 0.4)]
        respond, seen = self._notebook_oracle(rows)
        expected = {"preFilter": (["e1", "e2"], 2), "postFilter": (["e1"], 10), "strictPostFilter": ([], 2)}
        store = Mock(metric="cosine")
        store.names = self.n
        store.query.side_effect = respond
        profile = SearchProfile(filterable_fields={"region": "string"})
        compatible = SimpleNamespace(index_version=3, nlist=8, nprobe=2, dim=2, metric="cosine", watermark="")
        for mode, (ids, cut) in expected.items():
            for state in (None, compatible):
                with self.subTest(mode=mode, active=state is not None):
                    store.read_state.return_value = state
                    client = SearchClient(ehb.EventhouseSearchBackend(store), profile)
                    seen.clear()
                    result = client.search(vector_queries=[VectorQuery(vector=[1., 0.], k_nearest=2)], top=2,
                                           filter="region eq 'emea'", filter_mode=mode, debug=True)
                    self.assertEqual(result.ids(), ids)
                    self.assertTrue(set(result.ids()) <= {r[0] for r in rows if r[1] == "emea"})
                    ranked = [csl for csl in seen if "series_cosine_similarity" in csl]
                    self.assertEqual(len(ranked), 1)
                    self.assertTrue(ranked[0].endswith(f"| take {cut}"))
                    # Only preFilter filters before the cut; post filters filter the cut candidates.
                    self.assertEqual('region == "emea"' in ranked[0], mode == "preFilter")
                    info = result.debug["vector_queries"][0]
                    self.assertEqual(info["path"], "exact")
                    if mode != "preFilter":
                        self.assertEqual((info["strategy"], info["candidates"]), (mode, cut))

    def test_public_notebook_postfilter_candidate_boundary(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        store = Mock(metric="cosine")
        store.names = self.n
        profile = SearchProfile(filterable_fields={"region": "string"})
        for state, path in (
            (None, "exact"),
            (SimpleNamespace(index_version=3, nlist=8, nprobe=2, dim=2, metric="cosine", watermark=""), "exact"),
            (SimpleNamespace(index_version=3, nlist=8, nprobe=2, dim=2, metric="cosine",
                             watermark="2026-12-01T00:00:00Z"), "ivf"),
        ):
            with self.subTest(state=state):
                store.read_state.return_value = state
                store.query.reset_mock()
                store.query.side_effect = [[{"id": "match", "score": 1.0}], [{"id": "match"}]]
                client = SearchClient(ehb.EventhouseSearchBackend(store), profile)
                opts = dict(filter="region eq 'emea'", filter_mode="postFilter", top=1)
                result = client.search(vector_queries=[VectorQuery(vector=[1., 0.], k_nearest=10_000)],
                                       debug=True, **opts)
                self.assertEqual(result.ids(), ["match"])
                info = result.debug["vector_queries"][0]
                self.assertEqual((info["path"], info["candidates"]), (path, 50_000))
                ranked, filtered = [call.args[0] for call in store.query.call_args_list]
                self.assertIn("sort by score desc, id asc | take 50000", ranked.splitlines()[-1])
                self.assertNotIn('region == "emea"', ranked)
                self.assertIn('region == "emea"', filtered)

                store.query.reset_mock(side_effect=True)
                store.query.return_value = []
                # Paging raises the effective k from the explicit 1 to 10,001.
                with self.assertRaisesRegex(ValueError, r"postFilter.*(50,000|50000)"):
                    client.search(vector_queries=[VectorQuery(vector=[1., 0.], k_nearest=1)], skip=10_000, **opts)
                store.query.assert_not_called()

    def test_public_notebook_postfilter_checks_all_cuts_before_retrieval(self):
        from unittest.mock import Mock

        store = Mock(metric="cosine")
        store.names = self.n
        store.read_state.return_value = None
        store.query.return_value = []
        client = SearchClient(ehb.EventhouseSearchBackend(store), SearchProfile(filterable_fields={"region": "string"}))
        queries = [VectorQuery(vector=[1., 0.], k_nearest=k) for k in (2, 10_001)]
        with self.assertRaisesRegex(ValueError, r"postFilter.*(50,000|50000)"):
            client.search(vector_queries=queries, filter="region eq 'emea'", filter_mode="postFilter", top=1)
        store.query.assert_not_called()

    def test_bm25_query_shape(self):
        q = ehb.bm25_query(self.n, ["title", "body"], {"alpha": 1.5, 'q"x': 0.5}, 20, 37.5, None, BM25Params())
        self.assertIn('title has_any ("alpha", "q\\"x")', q)
        self.assertIn('strcat(tostring(title), " ", tostring(body))', q)
        self.assertIn("sort by score desc, id asc | take 20", q)
        d = ehb.df_query(self.n, ["body"], ["alpha", "beta"])
        self.assertIn('union (fvs_source | where body has "alpha"', d)


class TestLlmRerankParsing(unittest.TestCase):
    def test_parse(self):
        s = AzureOpenAIChatReranker.parse_scores('noise {"scores": [4, 9, -1]} tail', 4)
        self.assertEqual(s.tolist(), [4.0, 4.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main(verbosity=1)
