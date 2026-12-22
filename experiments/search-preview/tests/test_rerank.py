"""Tests for the dedicated rerankers (docs/16-sdk-fast-reranking.md).

Run from experiments/search-preview:  python3 tests/test_rerank.py
No network and no model download: the ONNX cross-encoder runs against a fake tokenizer and a
fake onnxruntime session; the web API reranker runs against a fake transport.
"""
import json
import os
import sys
import threading
import time
import unittest
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if os.environ.get("FVS_TEST_INSTALLED") != "1":
    sys.path.insert(0, os.path.join(HERE, "..", "python"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore", category=UserWarning)

from test_sdk import hashing_vectorizer, make_docs, make_index  # noqa: E402
from fabric_vecsearch.preview.documents import SearchClient  # noqa: E402
from fabric_vecsearch.preview.documents._ai import SemanticReranker  # noqa: E402
from fabric_vecsearch.preview.documents._engine import LocalEngine  # noqa: E402
from fabric_vecsearch.preview.documents._http import HttpPipeline, Response  # noqa: E402
from fabric_vecsearch.preview.documents._rerank import parallel_score  # noqa: E402
from fabric_vecsearch.preview.documents.indexes.models import FabricRerankerParameters  # noqa: E402
from fabric_vecsearch.preview.documents.models import VectorizableTextQuery  # noqa: E402
from fabric_vecsearch.preview.documents.rerankers import (CachedReranker, CascadeReranker,  # noqa: E402
                                                          FeatureReranker, OnnxCrossEncoder, best_window)

QUERY = "solar panel efficiency in winter"
PASSAGES = [
    "Gardening tips for spring: planting tulips and roses in clay soil.",                       # 0 irrelevant
    "Solar panel efficiency drops in winter because of shorter days and snow on the panels.",   # 1 best
    "Panel discussion on winter sports and efficiency of ski lifts.",                           # 2 lexical trap
    "Photovoltaic output in cold months: solar panels are more efficient when it is cold, "
    "but winter daylight is short.",                                                            # 3 good
    "Efficiency of wind turbines in summer.",                                                   # 4 weak
]


class FakeEncoding:
    def __init__(self, n):
        self.ids = list(range(1, n + 1))
        self.attention_mask = [1] * n
        self.type_ids = [0] * n


class FakeTokenizer:
    def __init__(self):
        self.calls = 0

    def encode_batch(self, pairs):
        self.calls += 1
        n = max(len((q + " " + p).split()) for q, p in pairs)
        return [FakeEncoding(n) for _ in pairs]


class FakeInput:
    def __init__(self, name):
        self.name = name


class FakeSession:
    """Scores a pair by how many query words the passage holds: the logit is that count - 2."""

    def __init__(self, inputs=("input_ids", "attention_mask", "token_type_ids"), two_class=False):
        self.inputs, self.two_class, self.feeds, self.batches = inputs, two_class, [], []
        self.pending = []

    def get_inputs(self):
        return [FakeInput(n) for n in self.inputs]

    def run(self, _outputs, feed):
        self.feeds.append(sorted(feed))
        batch, self.pending = self.pending[:len(feed["input_ids"])], self.pending[len(feed["input_ids"]):]
        self.batches.append(len(batch))
        rows = [[-1.0, float(x)] if self.two_class else [float(x)] for x in batch]
        return [rows]


def overlap_logits(session, query, passages):
    q = set(query.lower().split())
    session.pending = [len(q & set(p.lower().replace(",", " ").split())) - 2.0 for p in passages]


class TestFeatureReranker(unittest.TestCase):
    def test_orders_relevant_first_on_0_to_4(self):
        r = FeatureReranker()
        s = r.score(QUERY, PASSAGES)
        self.assertTrue(all(0.0 <= x <= 4.0 for x in s))
        _, order = r.rank(QUERY, PASSAGES)
        self.assertEqual(order[0], 1)
        self.assertLess(order.index(1), order.index(2))
        self.assertEqual(order[-1], 0)

    def test_retrieval_score_feature_breaks_ties(self):
        r = FeatureReranker()
        same = ["solar panel winter"] * 3
        hits = [{"score": 0.1}, {"score": 0.9}, {"score": 0.5}]
        _, order = r.rank("solar panel winter", same, hits)
        self.assertEqual(order, [1, 2, 0])

    def test_fast_enough(self):
        r = FeatureReranker()
        ps = [(PASSAGES[i % 5] + " ") * 8 for i in range(50)]       # 50 passages of ~100 words
        r.score(QUERY, ps)                                             # warm the stemmer
        t = time.perf_counter()
        for _ in range(20):
            r.score(QUERY, ps)
        ms = (time.perf_counter() - t) * 1000 / 20
        self.assertLess(ms, 60.0, f"{ms:.2f} ms per 50 passages")      # typically a few ms in CPython

    def test_fit_learns_from_labels(self):
        r = FeatureReranker(weights={"retrieval": 0.0, "coverage": 0.0, "bm25": 0.0, "phrase": 0.0,
                                     "proximity": 0.0, "position": 0.0, "density": 0.0, "_bias": 0.0})
        before = r.score(QUERY, PASSAGES)
        self.assertEqual(len(set(round(x, 6) for x in before)), 1)    # all-zero weights: no signal
        ex = [(QUERY, PASSAGES, None, [0, 4, 1, 3, 1]),
              ("wind turbine summer", PASSAGES, None, [0, 0, 0, 0, 4]),
              ("tulips roses clay soil", PASSAGES, None, [4, 0, 0, 0, 0])]
        w = r.fit(ex, epochs=400)
        self.assertGreater(w["coverage"], 0.5)
        _, order = r.rank(QUERY, PASSAGES)
        self.assertEqual(order[0], 1)
        FeatureReranker(weights=r.to_dict())                           # round-trips

    def test_rejects_unknown_weights(self):
        with self.assertRaises(ValueError):
            FeatureReranker(weights={"nope": 1.0})


class TestBestWindow(unittest.TestCase):
    def test_keeps_the_densest_span(self):
        filler = " ".join(f"w{i}" for i in range(300))
        text = filler + " solar panel efficiency in winter is lower " + filler
        win = best_window(QUERY, text, 20)
        self.assertEqual(len(win.split()), 20)
        self.assertIn("solar panel efficiency", win)

    def test_short_text_unchanged(self):
        self.assertEqual(best_window(QUERY, "short text", 20), "short text")


class TestOnnxCrossEncoder(unittest.TestCase):
    def test_batches_feeds_and_scales(self):
        sess, tok = FakeSession(), FakeTokenizer()
        ce = OnnxCrossEncoder(session=sess, tokenizer=tok, batch_size=2, passage_words=0)
        overlap_logits(sess, QUERY, PASSAGES)
        s = ce.score(QUERY, PASSAGES)
        self.assertEqual(sess.batches, [2, 2, 1])
        self.assertEqual(tok.calls, 3)
        self.assertEqual(sess.feeds[0], ["attention_mask", "input_ids", "token_type_ids"])
        self.assertTrue(all(0 <= x <= 4 for x in s))
        self.assertEqual(max(range(5), key=lambda i: s[i]), 1)

    def test_two_class_head_and_no_token_types(self):
        sess = FakeSession(inputs=("input_ids", "attention_mask"), two_class=True)
        ce = OnnxCrossEncoder(session=sess, tokenizer=FakeTokenizer())
        overlap_logits(sess, QUERY, PASSAGES)
        s = ce.score(QUERY, PASSAGES)
        self.assertEqual(sess.feeds[0], ["attention_mask", "input_ids"])
        self.assertEqual(max(range(5), key=lambda i: s[i]), 1)

    def test_needs_model_and_tokenizer(self):
        with self.assertRaises(ValueError):
            OnnxCrossEncoder()
        with self.assertRaises(ValueError):
            OnnxCrossEncoder("m.onnx")


class Counting:
    name = "counting"

    def __init__(self, fn):
        self.fn, self.seen = fn, []

    def __call__(self, q, ps):
        self.seen.append(len(ps))
        return self.fn(q, ps)


def overlap(q, ps):
    qs = set(q.lower().split())
    return [min(4.0, float(len(qs & set(p.lower().split())))) for p in ps]


class TestCascadeAndCache(unittest.TestCase):
    def test_windows_shrink_and_survivors_lead(self):
        first, second = Counting(lambda q, ps: [4.0 - i * 0.01 for i in range(len(ps))]), Counting(
            lambda q, ps: [float(i) for i in range(len(ps))])            # reverses the head
        c = CascadeReranker([(first, 10), (second, 3)])
        ps = [f"p{i}" for i in range(12)]
        scores, order = c.rank("q", ps)
        self.assertEqual((first.seen, second.seen), ([10], [3]))
        self.assertEqual(order[:3], [2, 1, 0])
        self.assertEqual(order[3:10], list(range(3, 10)))
        self.assertEqual(order[10:], [10, 11])
        self.assertEqual([t["window"] for t in c.last_trace], [10, 3])

    def test_early_exit_skips_expensive_stage(self):
        expensive = Counting(overlap)
        c = CascadeReranker([(lambda q, ps: [4.0] + [0.5] * (len(ps) - 1), 10), (expensive, 3)],
                            early_exit_margin=1.0)
        c.rank("q", [f"p{i}" for i in range(10)])
        self.assertEqual(expensive.seen, [])
        self.assertIn({"early_exit_after": 0}, c.last_trace)

    def test_windows_must_not_grow(self):
        with self.assertRaises(ValueError):
            CascadeReranker([(overlap, 5), (overlap, 10)])

    def test_cache_scores_only_misses(self):
        inner = Counting(overlap)
        c = CachedReranker(inner, size=100, ttl_seconds=60)
        a = c.score(QUERY, PASSAGES)
        b = c.score("  Solar panel EFFICIENCY in winter ", PASSAGES)        # normalised query: all hits
        self.assertEqual(a, b)
        self.assertEqual(inner.seen, [5])
        c.score(QUERY, PASSAGES[:4] + ["a changed document"])
        self.assertEqual(inner.seen, [5, 1])
        self.assertEqual((c.hits, c.misses), (9, 6))

    def test_cache_ttl_and_size(self):
        inner = Counting(overlap)
        c = CachedReranker(inner, size=3, ttl_seconds=0.0)
        c.score("q", ["a", "b"])
        time.sleep(0.01)
        c.score("q", ["a", "b"])
        self.assertEqual(inner.seen, [2, 2])
        c.score("q", ["c", "d", "e", "f"])
        self.assertLessEqual(len(c._d), 3)

    def test_parallel_score_keeps_order(self):
        threads = set()

        def fn(chunk):
            threads.add(threading.get_ident())
            time.sleep(0.02)
            return [float(x[1:]) for x in chunk]
        ps = [f"p{i}" for i in range(10)]
        self.assertEqual(parallel_score(fn, ps, 4), [float(i) for i in range(10)])
        self.assertGreater(len(threads), 1)


class TestParameters(unittest.TestCase):
    def test_validation(self):
        P = FabricRerankerParameters
        with self.assertRaises(ValueError):
            P(kind="nope")
        with self.assertRaises(ValueError):
            P(kind="onnxCrossEncoder", model_path="m.onnx")
        with self.assertRaises(ValueError):
            P(kind="cascade")
        with self.assertRaises(ValueError):
            P(kind="cascade", window=20, stages=[P(kind="feature", window=50)])
        with self.assertRaises(ValueError):
            P(kind="cascade", window=50, stages=[P(kind="feature", window=10), P(kind="feature", window=20)])
        with self.assertRaises(ValueError):
            P(kind="webApi", url="https://x", parallel_requests=0)
        p = P(kind="cascade", window=50, cache_size=100,
              stages=[P(kind="feature", window=50), P(kind="webApi", url="https://x", window=10)])
        self.assertEqual(json.loads(json.dumps(p.as_dict()))["stages"][1]["window"], 10)

    def test_web_api_parallel_and_trimmed_through_parameters(self):
        calls = []

        def transport(method, url, headers, body):
            b = json.loads(body)
            calls.append(len(b["documents"]))
            return Response(200, {}, json.dumps({"scores": overlap(b["query"], b["documents"])}).encode())
        sr = SemanticReranker(HttpPipeline(transport=transport), None)
        p = FabricRerankerParameters(kind="webApi", url="https://rerank.example/score", window=10,
                                     parallel_requests=3, passage_words=6, cache_size=50)
        ps = PASSAGES * 2
        s, order = sr.rank(QUERY, ps, p)
        self.assertEqual(sorted(calls), [3, 3, 4])
        self.assertIn(order[0], (1, 6))
        sr.rank(QUERY, ps, p)                                    # same configuration: built once, cached
        self.assertEqual(len(calls), 3)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.centers = make_docs()

    def client(self, params):
        from test_sdk import sdk_profile
        idx = make_index()
        idx.semantic_search.configurations[0].fabric_reranker = params
        eng = LocalEngine(idx, self.docs)
        with sdk_profile("1"):
            return SearchClient("memory://", idx.name, None, fabric_engine=eng, vectorizer=hashing_vectorizer,
                                page_size=10)

    def run_query(self, client):
        r = client.search("alpha bravo", query_type="semantic", semantic_configuration_name="sem",
                          vector_queries=[VectorizableTextQuery(text="alpha bravo", k_nearest_neighbors=30)], top=10)
        return list(r), r.get_debug_info()

    def test_feature_reranker_needs_no_network(self):
        res, dbg = self.run_query(self.client(FabricRerankerParameters(kind="feature", window=30)))
        rr = [x["@search.reranker_score"] for x in res]
        self.assertEqual(len(res), 10)
        self.assertEqual(rr, sorted(rr, reverse=True))
        self.assertIn("rerank_ms", dbg)

    def test_cascade_reports_stages(self):
        P = FabricRerankerParameters
        p = P(kind="cascade", window=30, stages=[P(kind="feature", window=30), P(kind="feature", window=10,
              feature_weights={"bm25": 3.0})])
        res, dbg = self.run_query(self.client(p))
        self.assertEqual([s["window"] for s in dbg["rerank_stages"]], [30, 10])
        self.assertEqual(len(res), 10)

    def test_reranker_object_as_override(self):
        from test_sdk import sdk_profile
        idx = make_index()
        eng = LocalEngine(idx, self.docs)
        with sdk_profile("1"):
            c = SearchClient("memory://", idx.name, None, fabric_engine=eng, vectorizer=hashing_vectorizer,
                             reranker=CachedReranker(FeatureReranker()), page_size=10)
        a, _ = self.run_query(c)
        b, _ = self.run_query(c)
        self.assertEqual([x["id"] for x in a], [x["id"] for x in b])
        self.assertGreater(c._rt.reranker.override.hits, 0)



class TestCacheConsistency(unittest.TestCase):
    def test_window_relative_scores_do_not_depend_on_cache_history(self):
        from fabric_vecsearch.preview.documents.rerankers import CachedReranker, FeatureReranker
        q = "reset password"
        p = ["reset your password from the sign-in page", "invoices are monthly", "password rules and resets",
             "parcels ship in two days"]
        hits = [{"score": 0.9}, {"score": 0.5}, {"score": 0.7}, {"score": 0.1}]
        fresh = FeatureReranker().score(q, p, hits)
        c = CachedReranker(FeatureReranker(), size=100, ttl_seconds=60)
        c.score(q, p[:2], hits[:2])                      # a smaller window first (another page / query)
        self.assertEqual(c.score(q, p, hits), fresh)     # the full window scores as if uncached
        self.assertEqual(c.score(q, p, hits), fresh)     # and a repeat is a cache hit
        self.assertGreaterEqual(c.hits, len(p))

if __name__ == "__main__":
    unittest.main(verbosity=1)
