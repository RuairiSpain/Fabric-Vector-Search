"""Tests for fabric_search._native.

Run:  python -m pytest experiments/performance/tests   (or: python experiments/performance/tests/test_perf.py)

* Reference kernels and codecs are checked against plain NumPy maths.
* Parity tests (native vs reference) run only when the compiled module is installed (CI wheel job).
* The store is tested end to end with MemoryIO (no OneLake): full index, partial index with
  inserts / updates / deletes for all three change modes, codecs with rescoring, truncation,
  sorted layout, disk spill, in-memory search, maintenance and live validation.
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

import fabric_search._native as native  # noqa: E402
from fabric_search._native import _reference as ref  # noqa: E402
from fabric_search._native import kernels as K  # noqa: E402
from fabric_search._native._backend import NATIVE  # noqa: E402
from fabric_search._indexing.codecs import Codec  # noqa: E402
from fabric_search._indexing.stores.delta_config import PerfConfig  # noqa: E402
from fabric_search._indexing.stores.layout import SortedSpill  # noqa: E402
from fabric_search._indexing.stores.delta_lakehouse import FastLakehouseStore  # noqa: E402
from fabric_search._indexing.stores.tableio import MemoryIO, sql_where  # noqa: E402

from fabric_search._indexing import IndexConfig, ReindexPolicy  # noqa: E402
from fabric_search._indexing.manager import VectorIndexManager  # noqa: E402
from fabric_search._indexing.trainer import _cluster_sums as root_cluster_sums  # noqa: E402
from fabric_search._indexing.trainer import assign as root_assign  # noqa: E402


def blobs(n=6000, d=32, centers=60, spread=0.3, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((centers, d)).astype("float32") + shift
    return (c[rng.integers(0, centers, n)] + spread * rng.standard_normal((n, d))).astype("float32")


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ============================================================================ kernels

class TestReferenceKernels(unittest.TestCase):
    def test_normalize_matches_root(self):
        x = blobs(500, 17)
        x[3] = 0
        out = ref.l2_normalize(x)
        np.testing.assert_allclose(np.linalg.norm(out[[0, 1, 4]], axis=1), 1, rtol=1e-6)
        self.assertEqual(float(np.abs(out[3]).sum()), 0.0)

    def test_assign_matches_root(self):
        x = unit(blobs(3000, 24))
        c = unit(blobs(50, 24, seed=3))
        for metric in ("cosine", "euclidean"):
            s, l = ref.assign_lists(x, c, metric)
            rs, rl = root_assign(x, c, metric)
            self.assertGreaterEqual(np.mean(l[:, 0] == rl), 0.999)
            np.testing.assert_allclose(s[:, 0], rs, rtol=1e-4, atol=1e-4)

    def test_assign_topn_sorted_and_padded(self):
        x, c = unit(blobs(100, 8)), unit(blobs(5, 8, seed=1))
        s, l = ref.assign_lists(x, c, "cosine", topn=7)
        self.assertTrue((np.diff(s[:, :5], axis=1) <= 1e-7).all())
        self.assertTrue(np.isnan(s[:, 5:]).all() and (l[:, 5:] == -1).all())

    def test_cluster_sums_matches_root(self):
        x = blobs(4000, 12)
        lab = np.random.default_rng(2).integers(0, 30, 4000)
        s, cnt = ref.cluster_sums(lab, x, 30)
        np.testing.assert_allclose(s, root_cluster_sums(lab, x, 30), rtol=1e-9)
        self.assertEqual(cnt.tolist(), np.bincount(lab, minlength=30).tolist())

    def test_truncate(self):
        x = blobs(10, 16)
        t = ref.truncate(x, 8)
        np.testing.assert_allclose(t, unit(x[:, :8]), rtol=1e-5)
        with self.assertRaises(ValueError):
            ref.truncate(x, 17)


class TestCodecs(unittest.TestCase):
    def setUp(self):
        self.x = unit(blobs(4000, 64))

    def test_bf16_round_to_nearest_even(self):
        v = np.array([[1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, -2.5, np.inf]], np.float32)
        out = ref.decode_bf16(ref.encode_bf16(v))[0]
        self.assertEqual(out[0], 1.0)                        # tie -> even
        self.assertEqual(out[1], np.float32(1.0 + 2 ** -6))  # tie -> even (upwards)
        self.assertEqual(out[2], -2.5)
        self.assertTrue(np.isinf(out[3]))

    def test_roundtrip_errors(self):
        for name, tol in (("float32", 0), ("bfloat16", 8e-3), ("float16", 1e-3)):
            c = Codec.calibrate(name, self.x)
            y = c.decode(c.encode(self.x))
            self.assertLessEqual(float(np.max(np.abs(y - self.x))), tol + 1e-7, name)
        c = Codec.calibrate("int8", self.x)
        err = np.abs(c.decode(c.encode(self.x)) - self.x)
        self.assertLess(float(np.percentile(err, 99)), float(c.params["scale"].max()))

    def test_bytes_per_vector(self):
        sizes = {n: Codec.calibrate(n, self.x).encode(self.x[:3]).shape[1] for n in native.CODECS}
        self.assertEqual(sizes, {"float32": 256, "bfloat16": 128, "float16": 128, "int8": 64, "binary": 8})

    def test_scores_equal_decoded_inner_products(self):
        q = self.x[7]
        for name in ("float32", "bfloat16", "float16", "int8"):
            c = Codec.calibrate(name, self.x)
            codes = c.encode(self.x)
            np.testing.assert_allclose(c.score(c.prepare_query(q), codes), c.decode(codes) @ q, rtol=1e-4, atol=1e-4)

    def test_binary_matches_packbits_and_hamming(self):
        c = Codec.calibrate("binary", self.x)
        codes = c.encode(self.x)
        np.testing.assert_array_equal(codes, np.packbits(self.x > c.params["mean"], axis=1))
        s = c.score(c.prepare_query(self.x[5]), codes)
        self.assertEqual(s[5], 64.0)
        ham = np.unpackbits(codes ^ codes[5], axis=1).sum(1).astype(np.int64)
        np.testing.assert_array_equal(s, 64 - 2 * ham)

    def test_ranges(self):
        c = Codec("float32", 64)
        codes = c.encode(self.x)
        s = c.score(self.x[0], codes, [(10, 12), (0, 1)])
        np.testing.assert_allclose(s, self.x[[10, 11, 0]] @ self.x[0], rtol=1e-6, atol=1e-6)

    def test_json_roundtrip(self):
        c = Codec.calibrate("int8", self.x)
        c2 = Codec.from_json(c.to_json())
        np.testing.assert_array_equal(c.encode(self.x[:10]), c2.encode(self.x[:10]))

    def test_invalid_codec_metadata_and_bytes_fail_closed(self):
        for definition in ('{"name":"binary","dim":8,"params":{}}',
                           '{"name":"int8","dim":1,"params":{"mid":[0],"scale":[-1]}}'):
            with self.assertRaises(ValueError):
                Codec.from_json(definition)
        with self.assertRaises(ValueError):
            Codec("float32", 2).decode(np.zeros((2, 4), dtype=np.uint8))

    def test_small_benchmark_uses_held_out_queries_and_clamps_k(self):
        from unittest.mock import patch
        from fabric_search._native.bench import codec_benchmark
        with patch.object(Codec, "calibrate", wraps=Codec.calibrate) as cal:
            df = codec_benchmark(np.eye(4, dtype=np.float32), n_queries=100, k=100, codecs=("int8",))
        self.assertEqual({len(call.args[1]) for call in cal.call_args_list}, {3})
        self.assertEqual(df["recall@3"].tolist(), [1.0, 1.0])

    def test_rescoring_recovers_int8_and_binary_recall(self):
        from fabric_search._native.bench import codec_benchmark
        df = codec_benchmark(blobs(8000, 128, 200), n_queries=60, codecs=("bfloat16", "int8", "binary"))
        r = {(row.codec, row.rescore): row["recall@10"] for _, row in df.iterrows()}
        self.assertGreaterEqual(r[("bfloat16", False)], 0.97)
        self.assertGreaterEqual(r[("int8", True)], 0.97)
        self.assertGreater(r[("binary", True)], r[("binary", False)])


class TestConfigAndAccelerate(unittest.TestCase):
    def test_codec_defaults(self):
        self.assertEqual(PerfConfig().keep_original, "none")
        p = PerfConfig(vector_codec="int8")
        self.assertEqual((p.keep_original, p.oversampling), ("bfloat16", 4.0))
        self.assertEqual(PerfConfig(vector_codec="binary").oversampling, 10.0)
        self.assertEqual(PerfConfig(vector_codec="int8", keep_original="none").oversampling, 1.0)
        with self.assertRaises(ValueError):
            PerfConfig(vector_codec="binary", keep_original="none")
        with self.assertRaises(ValueError):
            PerfConfig(vector_codec="int4")

    def test_accelerate_patches_and_restores(self):
        import fabric_search._indexing.trainer as tr
        before = tr.assign
        done = native.accelerate(force=True)
        try:
            self.assertIs(tr.assign, K.assign)
            self.assertIs(tr._cluster_sums, K.cluster_sums)
            self.assertIn("fabric_search._indexing.ivf", done["assign"])
            from fabric_search._indexing import train_centroids
            r = train_centroids(unit(blobs(3000, 16, 20)), 32, "cosine", "builtin_emeans", nepochs=2.0)
            self.assertEqual(r.centroids.shape, (32, 16))
        finally:
            native.deaccelerate()
        self.assertIs(tr.assign, before)

    def test_sql_where(self):
        self.assertEqual(sql_where([("a", "=", "x'y"), ("b", "in", [1, 2]), ("c", "not_null", None)]),
                         " WHERE \"a\" = 'x''y' AND \"b\" IN (1, 2) AND \"c\" IS NOT NULL")
        self.assertEqual(sql_where([("b", "in", [])]), " WHERE FALSE")


@unittest.skipUnless(NATIVE is not None, "compiled module not installed")
class TestNativeParity(unittest.TestCase):
    """Rust == NumPy reference. Runs in the CI wheel job."""

    def setUp(self):
        self.x = unit(blobs(5000, 96))
        self.c = unit(blobs(80, 96, seed=5))

    def test_kernels(self):
        np.testing.assert_allclose(NATIVE.l2_normalize(self.x * 3, 1e-12), ref.l2_normalize(self.x * 3), rtol=1e-5, atol=1e-6)
        for metric in ("cosine", "euclidean"):
            s1, l1 = NATIVE.assign_lists(self.x, self.c, metric, 3)
            s2, l2 = ref.assign_lists(self.x, self.c, metric, 3)
            self.assertGreaterEqual(np.mean(l1 == l2), 0.999)
            np.testing.assert_allclose(s1, s2, rtol=1e-4, atol=1e-4)
        lab = np.random.default_rng(1).integers(0, 80, 5000).astype(np.int64)
        a, ca = NATIVE.cluster_sums(lab, self.x, 80)
        b, cb = ref.cluster_sums(lab, self.x, 80)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(ca, cb)

    def test_codecs_bit_exact(self):
        np.testing.assert_array_equal(NATIVE.encode_bf16(self.x), ref.encode_bf16(self.x))
        np.testing.assert_array_equal(NATIVE.encode_f16(self.x), ref.encode_f16(self.x))
        cal = Codec.calibrate("int8", self.x)
        np.testing.assert_array_equal(NATIVE.encode_int8(self.x, cal.params["mid"], cal.params["scale"]),
                                      ref.encode_int8(self.x, cal.params["mid"], cal.params["scale"]))
        mean = self.x.mean(0).astype(np.float32)
        np.testing.assert_array_equal(NATIVE.encode_binary(self.x, mean), ref.encode_binary(self.x, mean))

    def test_scores(self):
        q = self.x[0]
        st, en = np.array([10, 0], np.int64), np.array([500, 3], np.int64)
        for name in ("float32", "bfloat16", "float16", "int8", "binary"):
            c = Codec.calibrate(name, self.x)
            codes = c.encode(self.x)
            v = c.view(codes)
            qp = c.prepare_query(q)
            if name == "float32":
                a, b = NATIVE.score_f32(qp, v, st, en), ref.score_f32(qp, v, st, en)
            elif name in ("bfloat16", "float16"):
                a, b = NATIVE.score_half(qp, v, name, st, en), ref.score_half(qp, v, name, st, en)
            elif name == "int8":
                a = NATIVE.score_int8(qp, v, c.params["mid"], c.params["scale"], st, en)
                b = ref.score_int8(qp, v, c.params["mid"], c.params["scale"], st, en)
            else:
                a, b = NATIVE.score_binary(qp, v, 96, st, en), ref.score_binary(qp, v, 96, st, en)
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4, err_msg=name)

    def test_versions_match(self):
        import fabric_search
        self.assertEqual(NATIVE.__version__.replace("-beta.", "b"), fabric_search.__version__,
                         "bump native/Cargo.toml, both pyproject.toml files and _version.py together")

    def test_errors_are_value_errors(self):
        with self.assertRaises(ValueError):
            NATIVE.assign_lists(self.x, unit(blobs(4, 8)), "cosine", 1)
        with self.assertRaises(ValueError):
            NATIVE.cluster_sums(np.array([999], np.int64), self.x[:1], 80)


# ============================================================================ layout

class TestSortedSpill(unittest.TestCase):
    def _run(self, budget):
        rng = np.random.default_rng(0)
        sp = SortedSpill(nlist=100, buckets=8, memory_budget_bytes=budget)
        for _ in range(5):
            lab = rng.integers(0, 100, 1000).astype(np.int32)
            sp.add({"id": np.array([f"r{i}" for i in rng.integers(0, 10 ** 6, 1000)]), "cluster_id": lab,
                    "code": rng.integers(0, 255, (1000, 4)).astype(np.uint8)})
        out = list(sp.sorted_batches(700))
        spilled = sp.spilled
        sp.close()
        lab = np.concatenate([b["cluster_id"] for b in out])
        return lab, spilled

    def test_sorted_in_memory_and_spilled(self):
        lab_mem, s1 = self._run(10 ** 9)
        lab_disk, s2 = self._run(0)
        self.assertFalse(s1)
        self.assertTrue(s2)
        self.assertEqual(len(lab_mem), 5000)
        self.assertTrue((np.diff(lab_mem) >= 0).all())
        np.testing.assert_array_equal(lab_mem, lab_disk)


# ============================================================================ store end to end

SRC_SCHEMA = {"id": "int64", "embedding": "vector", "modified_at": "int64"}
BASE = "mem://ws/lh/Tables"


def make_store(io, perf=None, change_mode="cdf", nlist=64):
    st = FastLakehouseStore(BASE, "docs", change_mode=change_mode,
                            change_column="modified_at" if change_mode == "column" else None,
                            perf=perf or PerfConfig(batch_rows=2500), io=io)
    cfg = IndexConfig(metric="cosine", nlist=nlist, min_rows_for_index=100, backend="builtin_emeans",
                      validation_queries=60)
    return st, VectorIndexManager(st, cfg, ReindexPolicy(min_hours_between_reindex=0), verbose=False)


def seed_source(io, n=8000, d=48, seed=0):
    x = blobs(n, d, 80, seed=seed)
    io.put(f"{BASE}/docs", {"id": np.arange(n), "embedding": x, "modified_at": np.ones(n, np.int64)}, SRC_SCHEMA,
           configuration={"delta.enableChangeDataFeed": "true"})
    return x


def recall(store, x, n=30, k=10, seed=1):
    rng = np.random.default_rng(seed)
    hits = 0
    for i in rng.choice(len(x), n, replace=False):
        a = set(store.search(x[i], k)["id"])
        e = set(store.search_exact(x[i], k)["id"])
        hits += len(a & e)
    return hits / (n * k)


class TestStore(unittest.TestCase):
    def test_extreme_cosine_vectors_score_the_same_in_tail_and_index(self):
        io = MemoryIO()
        st = FastLakehouseStore(BASE, "docs", io=io)
        c = np.eye(2, dtype=np.float32)
        tiny, huge = np.finfo(np.float32).smallest_subnormal, np.finfo(np.float32).max
        io.put(st.src, {"id": [0], "embedding": [[.8, .6]], "modified_at": [1]}, SRC_SCHEMA)
        wm = st.capture_watermark()
        self.assertTrue(st.acquire_lock("seed", "test", 0))
        self.addCleanup(st.release_lock, "seed")
        st.write_centroids(1, c)
        st.assign_and_write(1, c, None, wm)
        from types import SimpleNamespace
        state = SimpleNamespace(watermark=wm, index_version=1, nprobe=2)
        st._active_state = lambda: state
        io.put(st.src, {"id": [1, 2, 3], "embedding": [[tiny, 0], [huge, 0], [0, 0]],
                        "modified_at": [2, 2, 2]}, SRC_SCHEMA)
        query = np.array([huge, 0], np.float32)
        before = st.search(query, 2)
        self.assertEqual(set(before["id"]), {"1", "2"})
        self.assertEqual(set(before["source"]), {"unindexed"})
        np.testing.assert_allclose(before["score"], 1, atol=1e-6)
        end = st.capture_watermark()
        self.assertEqual(st.assign_and_write(1, c, wm, end), 2)
        state.watermark = end
        after = st.search(query, 2)
        self.assertEqual(set(after["id"]), {"1", "2"})
        self.assertEqual(set(after["source"]), {"index"})
        np.testing.assert_allclose(after["score"], 1, atol=1e-6)

    def test_invalid_latest_vector_suppresses_old_in_cdf(self):
        io = MemoryIO()
        st = FastLakehouseStore(BASE, "docs", io=io)
        q = np.array([1., 0.], dtype=np.float32)
        c = np.array([[1., 0.], [-1., 0.]], dtype=np.float32)
        io.put(st.src, {"id": [0, 1, 2], "embedding": [[1., 0.], [.8, .6], [-1., 0.]],
                        "modified_at": [1, 1, 1]}, SRC_SCHEMA)
        wm = st.capture_watermark()
        self.assertTrue(st.acquire_lock("seed", "test", 0))
        self.addCleanup(st.release_lock, "seed")
        st.write_centroids(1, c)
        st.assign_and_write(1, c, None, wm)
        from types import SimpleNamespace
        state = SimpleNamespace(watermark=wm, index_version=1, nprobe=1)
        st._active_state = lambda: state
        io.merge_upsert(st.src, {"id": [0], "embedding": [[0., 0.]], "modified_at": [2]}, SRC_SCHEMA, key="id")
        self.assertEqual(st.search(q, 1)["id"].tolist(), ["1"])
        self.assertEqual(st.search(q, 1, include_tail=False)["id"].tolist(), ["0"])
        end = st.capture_watermark()
        st.assign_and_write(1, c, wm, end)
        state.watermark = end
        self.assertEqual(st.search(q, 1)["id"].tolist(), ["1"])
        io.merge_upsert(st.src, {"id": [2], "embedding": [[1., 0.]], "modified_at": [3]}, SRC_SCHEMA, key="id")
        self.assertEqual(st.search(q, 1)[["id", "source"]].values.tolist(), [["2", "unindexed"]])

    def test_cdf_nullable_ragged_changes_retain_membership_until_checkpoint(self):
        io = MemoryIO()
        st = FastLakehouseStore(BASE, "docs", io=io)
        c = np.array([[1., 0.]], dtype=np.float32)
        io.put(st.src, {"id": [0, 1, 2], "embedding": [[1., 0.], [.9, .4], [.8, .6]],
                        "modified_at": [1, 1, 1]}, SRC_SCHEMA)
        wm = st.capture_watermark()
        self.assertTrue(st.acquire_lock("seed", "test", 0))
        self.addCleanup(st.release_lock, "seed")
        st.write_centroids(1, c)
        st.assign_and_write(1, c, None, wm)
        from types import SimpleNamespace
        state = SimpleNamespace(watermark=wm, index_version=1, nprobe=1)
        st._active_state = lambda: state
        revisions = [(2, "0", None), (2, "1", np.array([1.])), (3, "0", c[0])]

        def cdf(_uri, start, end, _cols):
            latest = [r for r in revisions if start <= r[0] <= end]
            return {"_commit_version": np.array([r[0] for r in latest]),
                    "_change_type": np.full(len(latest), "update_postimage"),
                    "id": np.array([r[1] for r in latest]),
                    "embedding": np.array([r[2] for r in latest], dtype=object)}

        io.read_cdf = cdf
        io.version = lambda _uri: 2
        self.assertEqual(st.search(c[0], 1)["id"].tolist(), ["2"])
        self.assertEqual(st.assign_and_write(1, c, wm, "2"), 0)
        state.watermark = "2"
        self.assertEqual(st.search(c[0], 1)["id"].tolist(), ["2"])
        io.version = lambda _uri: 3
        self.assertEqual(st.search(c[0], 1)[["id", "source"]].values.tolist(), [["0", "unindexed"]])
        self.assertEqual(st.assign_and_write(1, c, "2", "3"), 1)
        state.watermark = "3"
        self.assertEqual(st.search(c[0], 1)[["id", "source"]].values.tolist(), [["0", "index"]])

    def test_cdf_overwrite_delete_plus_insert_is_an_update(self):
        st = FastLakehouseStore(BASE, "docs", io=MemoryIO())
        for flip in (False, True):                      # the row order inside a commit is not defined
            order = np.arange(5)[::-1] if flip else np.arange(5)
            ups, dels = st._latest_changes({
                "id": np.array(["a", "a", "gone", "b", "b"])[order],
                "embedding": np.array([[1., 0.], [0., 1.], [1., 1.], [2., 0.], [3., 0.]])[order],
                "_change_type": np.array(["delete", "insert", "delete", "insert", "delete"])[order],
                "_commit_version": np.array([2, 2, 2, 1, 2])[order]})
            self.assertEqual(ups["id"].tolist(), ["a"])
            self.assertEqual(ups["embedding"].tolist(), [[0., 1.]])
            self.assertEqual(sorted(dels.tolist()), ["b", "gone"])

    def test_cdf_duplicate_id_in_one_commit_is_reported_and_suppressed(self):
        st = FastLakehouseStore(BASE, "docs", io=MemoryIO())
        changes = {
            "id": np.array(["a", "a", "b", None], dtype=object),
            "embedding": np.array([[1., 0.], [0., 1.], [1., 1.], [1., 1.]]),
            "_change_type": np.array(["update_postimage", "update_postimage", "insert", "insert"]),
            "_commit_version": np.array([2, 2, 2, 2]),
        }
        with self.assertWarnsRegex(RuntimeWarning, "several new rows.*'a'"):
            ups, dels = st._latest_changes(changes)
        self.assertEqual((ups["id"].tolist(), dels.tolist()), (["b"], ["a"]))

    def test_cdf_changed_ids_do_not_consume_index_top_k(self):
        io = MemoryIO()
        st = FastLakehouseStore(BASE, "docs", io=io)
        q = np.array([1., 0.], dtype=np.float32)
        io.put(st.src, {"id": np.arange(4), "embedding": np.array(
            [[1., 0.], [.99, .1], [.9, .4], [.8, .6]], dtype=np.float32),
            "modified_at": np.ones(4, dtype=int)}, SRC_SCHEMA)
        wm = st.capture_watermark()
        self.assertTrue(st.acquire_lock("seed", "test", 0))
        try:
            st.write_centroids(1, q[None, :])
            st.assign_and_write(1, q[None, :], None, wm)
        finally:
            st.release_lock("seed")
        from types import SimpleNamespace
        st._active_state = lambda: SimpleNamespace(watermark=wm, index_version=1, nprobe=1)
        io.merge_upsert(st.src, {"id": np.array([0]), "embedding": -q[None, :],
                                 "modified_at": np.array([2])}, SRC_SCHEMA, key="id")
        io.delete_keys(st.src, "id", [1])
        self.assertEqual(st.search(q, 2)["id"].tolist(), ["2", "3"])

    def test_full_index_layout_and_search(self):
        io = MemoryIO()
        x = seed_source(io)
        st, mgr = make_store(io)
        rep = st.preflight()
        self.assertTrue(rep["ok"] and rep["cdf_enabled"] and rep["dimension"] == 48)
        state = mgr.full_index()
        self.assertEqual(state.rows_at_build, 8000)
        idx = io.tables[st.index_table(1)]
        lab = idx.versions[-1]["cluster_id"]
        self.assertTrue((np.diff(lab) >= 0).all(), "index rows must be written sorted by cluster_id")
        self.assertEqual(idx.configuration.get("delta.enableDeletionVectors"), "false")
        self.assertEqual(st.list_sizes(1, 64).sum(), 8000)
        self.assertGreaterEqual(recall(st, x), 0.9)
        hits = st.search(x[5], 5)
        self.assertEqual(hits["id"].iloc[0], "5")
        self.assertAlmostEqual(float(hits["score"].iloc[0]), 1.0, places=2)

    def test_incremental_cdf_inserts_updates_deletes(self):
        io = MemoryIO()
        x = seed_source(io)
        st, mgr = make_store(io)
        mgr.full_index()
        src = f"{BASE}/docs"
        new = blobs(300, 48, 80, seed=7)
        io.put(src, {"id": np.arange(8000, 8300), "embedding": new, "modified_at": np.full(300, 2)}, SRC_SCHEMA)
        # tail: unindexed rows are searchable before the partial index runs
        self.assertEqual(st.search(new[0], 3)["id"].iloc[0], "8000")
        self.assertEqual(st.search(new[0], 3)["source"].iloc[0], "unindexed")
        upd = -x[10]
        io.merge_upsert(src, {"id": np.array([10]), "embedding": upd[None, :], "modified_at": np.array([3])},
                        SRC_SCHEMA, key="id")
        io.delete_keys(src, "id", [11, 12])
        io.delete_keys(src, "id", [8001])
        io.put(src, {"id": np.array([8001]), "embedding": new[1:2], "modified_at": np.array([4])}, SRC_SCHEMA)
        n = mgr.incremental_index()
        self.assertEqual(n, 301)                         # 300 new ids (8001: deleted then re-inserted) + id 10 updated
        ids = set(io.tables[st.index_table(1)].versions[-1]["id"])
        self.assertNotIn("11", ids)
        self.assertIn("8001", ids)                       # deleted then re-inserted: latest change wins
        self.assertEqual(len(ids), 8000 + 300 - 2)
        top = st.search(upd, 1)
        self.assertEqual((top["id"].iloc[0], top["source"].iloc[0]), ("10", "index"))

    def test_incremental_column_and_antijoin(self):
        for mode in ("column", "antijoin"):
            io = MemoryIO()
            seed_source(io)
            st, mgr = make_store(io, change_mode=mode)
            mgr.full_index()
            new = blobs(200, 48, 80, seed=9)
            io.put(f"{BASE}/docs", {"id": np.arange(9000, 9200), "embedding": new, "modified_at": np.full(200, 5)},
                   SRC_SCHEMA)
            if mode == "antijoin":
                io.delete_keys(f"{BASE}/docs", "id", [0, 1])
            self.assertEqual(mgr.incremental_index(), 200, mode)
            ids = set(io.tables[st.index_table(1)].versions[-1]["id"])
            self.assertIn("9100", ids)
            if mode == "antijoin":
                self.assertNotIn("0", ids)

    def test_codecs_and_rescoring_end_to_end(self):
        for codec, floor in (("float32", 0.9), ("float16", 0.9), ("int8", 0.9), ("binary", 0.85)):
            io = MemoryIO()
            x = seed_source(io, n=5000, d=64)
            st, mgr = make_store(io, PerfConfig(vector_codec=codec, batch_rows=2000))
            mgr.full_index()
            cols = io.tables[st.index_table(1)].schema
            self.assertIn("embedding" if codec == "float32" else "code", cols)
            self.assertEqual("rescore" in cols, codec in ("int8", "binary"))
            self.assertGreaterEqual(recall(st, x, n=20), floor, codec)
            mem = st.load_in_memory()
            s, ids = mem.search(x[3], k=5)
            self.assertEqual(ids[0][0], "3", codec)

    def test_truncation(self):
        io = MemoryIO()
        x = seed_source(io, n=4000, d=64)
        st, mgr = make_store(io, PerfConfig(truncate_dimension=32, batch_rows=2000))
        state = mgr.full_index()
        self.assertEqual(state.dim, 32)
        self.assertEqual(st.load_centroids(1).shape[1], 32)
        r = recall(st, x, n=20)
        self.assertGreater(r, 0.3)                       # random blobs are not MRL-trained: loss is expected
        self.assertEqual(st.search(x[1], 1)["id"].iloc[0], "1")

    def test_spill_gives_same_index(self):
        outs = []
        for budget in (10 ** 10, 0):
            io = MemoryIO()
            seed_source(io, n=3000)
            st, mgr = make_store(io, PerfConfig(memory_budget_bytes=budget, batch_rows=700))
            mgr.full_index()
            b = io.tables[st.index_table(1)].versions[-1]
            outs.append((list(b["id"]), b["cluster_id"].tolist()))
            self.assertEqual(st._last_build["spilled"], budget == 0)
        self.assertEqual(outs[0], outs[1])

    def test_maintain_warm_reindex_and_live_validation(self):
        from fabric_search._indexing.validation import live_validation
        io = MemoryIO()
        seed_source(io)
        st, mgr = make_store(io)
        mgr.full_index()
        out = mgr.maintain()
        self.assertIn(out["decision"]["action"], ("none", "tune_nprobe"))
        checks = {c["check"]: c for c in live_validation(mgr, n_queries=15, k=10)}
        self.assertTrue(checks["stored vectors unit length (cosine)"]["passed"])
        self.assertTrue(checks["coverage: indexed / source rows"]["passed"])
        self.assertTrue(checks["a stored vector finds itself"]["passed"])
        # big drift -> policy re-index, warm start considered, version 2 active, version 1 kept for rollback
        io.put(f"{BASE}/docs", {"id": np.arange(20000, 26000), "embedding": blobs(6000, 48, 40, seed=4, shift=2.0),
                                "modified_at": np.full(6000, 9)}, SRC_SCHEMA)
        out = mgr.maintain()
        self.assertEqual(out["decision"]["action"], "reindex")
        self.assertEqual(st.read_state().index_version, 2)
        self.assertTrue(io.exists(st.index_table(1)))

    def test_rejects_quantized_euclidean(self):
        io = MemoryIO()
        seed_source(io, n=2000)
        st = FastLakehouseStore(BASE, "docs", metric="euclidean", perf=PerfConfig(vector_codec="int8"), io=io)
        self.assertTrue(st.acquire_lock("test", "build", 0))
        try:
            with self.assertRaises(ValueError):
                st.assign_and_write(1, unit(blobs(10, 48)), None, None)
        finally:
            st.release_lock("test")

    def test_fast_delta_writes_require_and_share_external_exclusion(self):
        from contextlib import contextmanager
        from fabric_search._indexing.stores.base import IndexBusyError, StaleStateError
        from fabric_search._indexing.stores.tableio import TableIO

        cloud = "abfss://workspace@example.invalid/lakehouse/Tables"
        st = FastLakehouseStore(cloud, "docs", io=TableIO())
        for op in (lambda: st.acquire_lock("a", "build", 0), st.compact):
            with self.assertRaisesRegex(RuntimeError, "external writer_coordinator"):
                op()
        with self.assertRaises(StaleStateError):
            st.drop_version(1)

        keys, compacted, active = [], [], set()

        @contextmanager
        def coordinate(key):
            keys.append(key)
            if key in active:
                raise IndexBusyError("busy")
            active.add(key)
            try:
                yield
            finally:
                active.remove(key)

        class FakeIO(TableIO):
            def compact(self, uri, zorder=None):
                self.assert_guard()
                compacted.append((uri, zorder))
                return {}

            def assert_guard(self):
                if not active:
                    raise AssertionError("called outside writer scope")

        io = FakeIO()
        first = FastLakehouseStore(cloud, "docs", io=io, writer_coordinator=coordinate)
        second = FastLakehouseStore(cloud, "docs", io=io, writer_coordinator=coordinate)
        self.assertTrue(first.acquire_lock("a", "build", 0))
        first.release_lock("wrong owner")
        self.assertTrue(first.holds_lock("a"))
        with self.assertRaises(IndexBusyError):
            second.compact(1)
        first.release_lock("a")
        self.assertFalse(first.holds_lock("a"))
        second.compact(1, zorder=True)
        self.assertEqual(keys, [first.lock_table] * 3)
        self.assertEqual(compacted, [(first.index_table(1), ["cluster_id"])])
        self.assertFalse(active)

    def test_lease_deletes_and_nan_log(self):
        io = MemoryIO()
        seed_source(io, n=2000)
        st, mgr = make_store(io, nlist=16)
        self.assertTrue(st.acquire_lock("a", "full_index", 60))
        other = FastLakehouseStore(BASE, "docs", perf=PerfConfig(batch_rows=2500), io=io)
        self.assertFalse(other.acquire_lock("b", "full_index", 60), "second claim must lose while the first is live")
        st.release_lock("a")
        self.assertTrue(other.acquire_lock("b", "full_index", 60), "lease is free after release")
        other.release_lock("b")
        mgr.full_index()
        self.assertEqual(st.list_versions(), [1])
        self.assertEqual(mgr.delete_ids(["3", "4", "nope"]), 2)
        self.assertNotIn("3", set(st.search(unit(blobs(1, 48))[0], 50)["id"]))
        # a source row removed without the change feed seeing it is reconciled
        io.delete_keys(f"{BASE}/docs", "id", [7])
        self.assertTrue(st.acquire_lock("test", "maintenance", 0))
        try:
            self.assertEqual(st.reconcile_deletes(1), 1)
            st.log("probe", 1, {"recall": float("nan"), "x": [float("inf"), 1.0]})
        finally:
            st.release_lock("test")
        details = str(io._snap(st.log_table)["details"][-1])
        self.assertIn('"recall": null', details)
        self.assertNotIn("NaN", details)


if __name__ == "__main__":
    unittest.main(verbosity=2)
