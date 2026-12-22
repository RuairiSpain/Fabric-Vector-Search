import os, sys, threading, time, unittest
from datetime import datetime, timedelta, timezone
from types import ModuleType
from unittest.mock import patch

import numpy as np

from fabric_search._indexing import (IndexConfig, ReindexPolicy, IVFSearcher, autotune_nprobe, assign,
                                     compute_health, decide_reindex, exact_search, prepare_vectors, recall_at_k,
                                     train_centroids, IndexState)
from fabric_search._indexing import kql
from fabric_search._indexing.trainer import quantization_mse

KUSTO = "https://x.kusto.fabric.microsoft.com"
KUSTO_HOSTS = ("x.kusto.fabric.microsoft.com",)


def blobs(n=20000, d=32, centers=120, spread=0.35, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((centers, d)).astype("float32") + shift
    return (c[rng.integers(0, centers, n)] + spread * rng.standard_normal((n, d))).astype("float32")


class TestVectors(unittest.TestCase):
    def test_cosine_extreme_finite_vectors(self):
        out, keep = prepare_vectors(np.array([[3e37, 4e37], [3e-38, 4e-38]], dtype=np.float32))
        self.assertEqual(keep.tolist(), [True, True])
        np.testing.assert_allclose(out, [[.6, .8], [.6, .8]], rtol=1e-6)

    def test_exact_euclidean_keeps_small_distances_at_large_offsets(self):
        x = np.array([[1e8 + 16, 1e8], [1e8 + 8, 1e8], [1e8, 1e8]], dtype=np.float32)
        scores, ids = exact_search(x, x[-1:], 99, "euclidean")
        np.testing.assert_array_equal(ids, [[2, 1, 0]])
        np.testing.assert_array_equal(scores, [[0, 64, 256]])

    def test_non_power_of_two_probe_cap_is_measured(self):
        c = np.array([[1, 0], [0, 1], [-1, 0]], np.float32)
        s = IVFSearcher(c, c[::-1], np.arange(3))
        p, curve = autotune_nprobe(s, c[:1], np.array([[2]]), k=1, nprobe_max=3)
        self.assertEqual((p, [r["nprobe"] for r in curve]), (3, [1, 2, 3]))
        self.assertEqual((curve[-1]["recall"], curve[-1]["mean_rows_scanned"]), (1.0, 3))

    def test_benchmark_holds_out_queries_and_clamps_small_corpus(self):
        from fabric_search._indexing.validation import offline_benchmark
        report = offline_benchmark(np.eye(4, dtype=np.float32), IndexConfig(nlist=16, recall_k=10),
                                   n_queries=100, baselines=())
        self.assertEqual((report["indexed_rows"], report["query_rows"], report["nlist"]), (3, 1, 3))
        self.assertTrue(any(row["check"].startswith("recall@3 ") for row in report["checks"]))

    def test_cosine_normalises_and_drops_bad_rows(self):
        x = np.array([[3, 4], [0, 0], [np.nan, 1], [1, 0]], dtype="float32")
        out, keep = prepare_vectors(x, "cosine")
        self.assertEqual(keep.tolist(), [True, False, False, True])
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-6)

    def test_dot_of_unit_vectors_equals_cosine(self):
        rng = np.random.default_rng(1)
        a, b = rng.standard_normal(16), rng.standard_normal(16)
        cos = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
        ua, _ = prepare_vectors([a], "cosine"); ub, _ = prepare_vectors([b], "cosine")
        self.assertAlmostEqual(float(ua[0] @ ub[0]), float(cos), places=5)


class TestTrainAndSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, _ = prepare_vectors(blobs(), "cosine")
        cls.x = x
        cls.k = 128
        cls.res = train_centroids(x, cls.k, "cosine", backend="builtin_emeans", nepochs=4)
        _, cls.labels = assign(x, cls.res.centroids, "cosine")

    def test_centroids_on_unit_sphere(self):
        np.testing.assert_allclose(np.linalg.norm(self.res.centroids, axis=1), 1.0, rtol=1e-4)

    def test_emeans_beats_random_centroids(self):
        rng = np.random.default_rng(0)
        rand = self.x[rng.choice(len(self.x), self.k, replace=False)]
        self.assertLess(self.res.mse, 0.8 * quantization_mse(self.x, rand, "cosine"))

    def test_recall_reaches_target_scanning_a_fraction(self):
        s = IVFSearcher(self.res.centroids, self.x, self.labels)
        rng = np.random.default_rng(2)
        q = self.x[rng.choice(len(self.x), 200, replace=False)]
        _, ex = exact_search(self.x, q, 10)
        p, curve = autotune_nprobe(s, q, ex, 10, 0.95)
        last = curve[-1]
        self.assertGreaterEqual(last["recall"], 0.95)
        self.assertLess(last["fraction_scanned"], 0.25)

    def test_exhaustive_probe_is_exact(self):
        s = IVFSearcher(self.res.centroids, self.x, self.labels)
        q = self.x[:20]
        _, ex = exact_search(self.x, q, 10)
        _, ids, _ = s.search(q, 10, nprobe=self.k)
        self.assertAlmostEqual(recall_at_k(ids, ex, 10), 1.0)

    def test_nlist_rule(self):
        cfg = IndexConfig()
        self.assertEqual(cfg.resolve_nlist(1_000_000), 1024)
        self.assertEqual(cfg.resolve_nlist(100), 16)


def make_state(x, c, rows_added=0, built_days_ago=1.0, nprobe=4):
    built = datetime.now(timezone.utc) - timedelta(days=built_days_ago)
    return IndexState(index_version=1, status="active", metric="cosine", nlist=len(c), nprobe=nprobe,
                      dim=x.shape[1], backend="builtin_emeans", built_at=built.isoformat(),
                      rows_at_build=len(x), baseline_mse=quantization_mse(x, c, "cosine"),
                      baseline_recall=0.97, watermark="", rows_added_since_build=rows_added)


class TestPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, _ = prepare_vectors(blobs(seed=0), "cosine")
        cls.x = x
        cls.res = train_centroids(x, 128, "cosine", backend="builtin_emeans", nepochs=4)
        _, cls.labels = assign(x, cls.res.centroids, "cosine")
        cls.sizes = np.bincount(cls.labels, minlength=128)

    def test_same_distribution_needs_nothing(self):
        recent, _ = prepare_vectors(blobs(4000, seed=0)[:4000], "cosine")
        st = make_state(self.x, self.res.centroids, rows_added=2000)
        rep = compute_health(st, self.res.centroids, self.sizes, recent, self.x, self.labels)
        dec = decide_reindex(rep, ReindexPolicy(), st)
        self.assertLess(rep.mse_ratio, 1.1)
        self.assertEqual(dec.action, "none", dec.reasons)

    def test_new_topic_triggers_reindex(self):
        drifted, _ = prepare_vectors(blobs(6000, centers=60, seed=9, spread=0.2), "cosine")
        st = make_state(self.x, self.res.centroids, rows_added=6000)
        rep = compute_health(st, self.res.centroids, self.sizes, drifted, self.x, self.labels)
        dec = decide_reindex(rep, ReindexPolicy(), st)
        self.assertGreater(rep.mse_ratio, 1.2)
        self.assertEqual(dec.action, "reindex")

    def test_recommend_mode_only_alerts(self):
        st = make_state(self.x, self.res.centroids, rows_added=len(self.x))   # 100% growth
        rep = compute_health(st, self.res.centroids, self.sizes, None, None, None)
        self.assertEqual(decide_reindex(rep, ReindexPolicy(mode="recommend"), st).action, "alert")
        self.assertEqual(decide_reindex(rep, ReindexPolicy(mode="auto"), st).action, "reindex")

    def test_cooldown_suppresses(self):
        st = make_state(self.x, self.res.centroids, rows_added=len(self.x))
        rep = compute_health(st, self.res.centroids, self.sizes, None, None, None)
        dec = decide_reindex(rep, ReindexPolicy(), st, last_reindex_at=datetime.now(timezone.utc) - timedelta(hours=1))
        self.assertEqual(dec.action, "alert")

    def test_age_trigger(self):
        st = make_state(self.x, self.res.centroids, built_days_ago=45)
        rep = compute_health(st, self.res.centroids, self.sizes, None, None, None)
        self.assertEqual(decide_reindex(rep, ReindexPolicy(), st).action, "reindex")

    def test_low_recall_tunes_nprobe_first(self):
        st = make_state(self.x, self.res.centroids, nprobe=1)
        rep = compute_health(st, self.res.centroids, self.sizes, None, self.x, self.labels)
        dec = decide_reindex(rep, ReindexPolicy(recall_min=0.9, recall_warn=0.93), st,
                             nprobe_tuner=lambda t: (8, 0.99))
        if rep.recall < 0.9:
            self.assertEqual(dec.action, "tune_nprobe")
            self.assertEqual(dec.new_nprobe, 8)


class TestKql(unittest.TestCase):
    def test_search_cuts_break_score_ties_by_probe_and_document_keys(self):
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        f = kql.search_function(n, 3, 8, "2026-12-20T05:00:00Z")
        self.assertIn("| sort by s desc, cluster_id asc | take nprobe", f)
        self.assertEqual(f.count("| sort by score desc, id asc | take k"), 3)
        self.assertIn("| sort by score desc, id asc | take k", kql.exact_function(n))
        self.assertIn("| sort by score desc, id asc", kql.search_rows_function(n, 8))

    def test_search_function_bakes_version_and_tail(self):
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        f = kql.search_function(n, 3, 8, "2026-12-20T05:00:00Z")
        self.assertIn("Docs_VecSearch(q:dynamic, k:int=10, nprobe:int=8)", f)
        self.assertIn("Docs_VecIndex_v3", f)
        self.assertIn("Docs_VecCentroids_v3", f)
        self.assertIn("ingestion_time() > datetime(2026-12-20T05:00:00Z)", f)
        self.assertIn("series_cosine_similarity", f)

    def test_update_policy_json(self):
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        p = kql.enable_update_policy(n, 2)
        self.assertIn('"Source": "Docs"', p)
        self.assertIn('"Query": "Docs_VecAssign_v2()"', p)

    def test_euclidean_score(self):
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        f = kql.search_function(n, 1, 4, "2026-01-01", metric="euclidean")
        self.assertIn("series_dot_product", f)
        a = kql.assign_function(n, 1, metric="euclidean")
        self.assertNotIn("(q,", a)


# --------------------------------------------------------------------------- effort presets / warm start
from fabric_search._indexing.manager import VectorIndexManager
from fabric_search._indexing.stores.base import VectorStore


class MemoryStore(VectorStore):
    """Minimal in-memory store so the manager can be exercised without Fabric."""

    def __init__(self, x):
        self.x = x
        self.versions, self.state, self.logs = {}, None, []

    def count_source_rows(self): return len(self.x)
    def capture_watermark(self): return "2026-12-20T00:00:00Z"
    def sample_source(self, n, until=None):
        idx = np.random.default_rng(0).choice(len(self.x), min(n, len(self.x)), replace=False)
        return idx, self.x[idx]
    def create_version(self, v): self.versions[v] = {}
    def write_centroids(self, v, c): self.versions[v]["c"] = c
    def assign_and_write(self, v, c, after, until):
        xp, _ = prepare_vectors(self.x, self.metric)
        _, self.versions[v]["labels"] = assign(xp, c, self.metric)
        self.versions[v]["x"] = xp
        return len(xp)
    def finalize_layout(self, v): pass
    def activate(self, state, previous): self.state = state
    def set_watermark(self, state): self.state = state
    def drop_version(self, v): self.versions.pop(v, None)
    def read_state(self): return self.state
    def write_state(self, state): self.state = state
    def log(self, action, v, details): self.logs.append((action, v, details))
    def load_centroids(self, v): return self.versions[v]["c"]
    def list_sizes(self, v, nlist): return np.bincount(self.versions[v]["labels"], minlength=nlist)
    def sample_index(self, v, n, since=None): return self.versions[v]["x"][:n], self.versions[v]["labels"][:n]
    def sample_recent_source(self, since, n): return self.x[-n:]
    def search(self, query, k, nprobe):
        self.last_nprobe = nprobe
        return nprobe
    def search_exact(self, query, k): return None


class TestEffortPresets(unittest.TestCase):
    def test_balanced_matches_previous_defaults(self):
        c = IndexConfig()
        self.assertEqual((c.nepochs, c.max_points_per_centroid, c.target_recall, c.nprobe_max),
                         (5.0, 256, 0.95, 128))

    def test_presets_fill_and_explicit_values_win(self):
        f = IndexConfig(build_effort="fast", search_effort="accurate")
        self.assertEqual((f.nepochs, f.max_points_per_centroid, f.warm_start_nepochs), (2.0, 64, 2.0))
        self.assertEqual((f.target_recall, f.nprobe_max), (0.98, 512))
        o = IndexConfig(build_effort="fast", nepochs=4.0, target_recall=0.97)
        self.assertEqual((o.nepochs, o.max_points_per_centroid, o.target_recall), (4.0, 64, 0.97))

    def test_bad_effort_rejected_and_json_round_trip(self):
        with self.assertRaises(ValueError):
            IndexConfig(build_effort="max")
        c = IndexConfig(build_effort="accurate", nprobe_max=64)
        self.assertEqual(IndexConfig.from_json(c.to_json()), c)

    def test_query_effort_scales_nprobe(self):
        x = blobs(6000, 16, 40)
        st = MemoryStore(x)
        m = VectorIndexManager(st, IndexConfig(nlist=64, min_rows_for_index=0), verbose=False)
        m.full_index()
        base = st.state.nprobe
        m.search(x[0], effort="accurate")
        self.assertEqual(st.last_nprobe, min(64, max(1, round(base * 2))))
        m.search(x[0], effort="fast")
        self.assertEqual(st.last_nprobe, max(1, round(base * 0.5)))
        m.search(x[0], nprobe=7, effort="fast")
        self.assertEqual(st.last_nprobe, 7)


class TestWarmStart(unittest.TestCase):
    def test_reindex_warm_starts_from_previous_centroids(self):
        x = blobs(8000, 16, 40)
        st = MemoryStore(x)
        m = VectorIndexManager(st, IndexConfig(nlist=64, min_rows_for_index=0, backend="builtin_emeans"),
                               verbose=False)
        m.full_index()
        first = [d for a, _, d in st.logs if a == "full_index"][-1]
        self.assertEqual(first["train_mode"], "cold")
        st.x = np.vstack([x, blobs(2000, 16, 40)])          # more rows, same topics
        m.full_index(reason="drift")
        second = [d for a, _, d in st.logs if a == "full_index"][-1]
        self.assertEqual(second["train_mode"], "warm")
        # a completely different corpus is too far from the old centroids: train cold
        st.x = blobs(8000, 16, 40, seed=42, shift=3.0)
        m.full_index(reason="new corpus")
        third = [d for a, _, d in st.logs if a == "full_index"][-1]
        self.assertEqual(third["train_mode"], "cold")

    def test_warm_start_matches_cold_quality_with_fewer_passes(self):
        old, _ = prepare_vectors(blobs(15000, 32, 100), "cosine")
        new, _ = prepare_vectors(np.vstack([blobs(9000, 32, 100), blobs(6000, 32, 60, seed=9, shift=1.0)]), "cosine")
        prev = train_centroids(old, 128, "cosine", "builtin_emeans", nepochs=5.0)
        cold = train_centroids(new, 128, "cosine", "builtin_emeans", nepochs=5.0)
        warm = train_centroids(new, 128, "cosine", "builtin_emeans", nepochs=IndexConfig().warm_start_nepochs,
                               init=prev.centroids)
        self.assertTrue(warm.recipe["warm_start"])
        self.assertLess(warm.mse, cold.mse * 1.02)

    def test_auto_backend_uses_builtin_for_warm_start(self):
        x, _ = prepare_vectors(blobs(3000, 16, 20), "cosine")
        r0 = train_centroids(x, 32, "cosine", "builtin_emeans")
        r = train_centroids(x, 32, "cosine", "auto", nepochs=2.0, init=r0.centroids)
        self.assertEqual(r.backend, "builtin_emeans")



# --------------------------------------------------------------------------- review fixes
from fabric_search._indexing.stores.base import ChangeFeedUnavailable, IndexBusyError, StaleStateError
from fabric_search._indexing.ivf import recall_at_k


class LeaseStore(MemoryStore):
    """MemoryStore with a lease, existing-version listing and an optional failure injector."""

    def __init__(self, x, holder=None):
        super().__init__(x)
        self.holder, self.fail_next_incremental = holder, None
        self.assign_mode = None
        self.ranges = []

    def acquire_lock(self, owner, op, ttl):
        if self.holder not in (None, owner):
            return False
        self.holder = owner
        return True

    def release_lock(self, owner):
        if self.holder == owner:
            self.holder = None

    def holds_lock(self, owner):
        return self.holder == owner

    def list_versions(self):
        return sorted(self.versions)

    def assign_and_write(self, v, c, after, until):
        if after is not None:
            if self.fail_next_incremental:
                e, self.fail_next_incremental = self.fail_next_incremental, None
                raise e
            self.ranges.append((after, until))
            return 0
        return super().assign_and_write(v, c, after, until)


class TestReviewFixes(unittest.TestCase):
    def setUp(self):
        self.x = blobs(6000, 16, 30)

    def mgr(self, st, **kw):
        return VectorIndexManager(st, IndexConfig(min_rows_for_index=100, validation_queries=50), verbose=False, **kw)

    # ---- KQL
    def test_kql_identifiers_and_strings_are_escaped(self):
        self.assertEqual(kql._q("Docs"), "Docs")
        self.assertEqual(kql._q("we'ird\\"), "['we\\'ird\\\\']")
        self.assertEqual(kql.s('a"b\\c'), '"a\\"b\\\\c"')
        with self.assertRaises(ValueError):
            kql.KqlNames("Docs\x00", "id", "v")
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        cmd = kql.log_command(n, "it's", 1, '{"a": "b\'c"}')
        self.assertIn('action = "it\'s"', cmd)
        self.assertIn("parse_json(@'{\"a\": \"b''c\"}')", cmd)

    def test_version_tables_are_recreated_not_merged(self):
        cmds = kql.version_table_commands(kql.KqlNames("Docs", "id", "v"), 4)
        self.assertTrue(cmds[0].startswith(".drop table Docs_VecIndex_v4 ifexists"))
        self.assertFalse(any("create-merge" in c for c in cmds))

    def test_search_function_skips_stale_and_deleted_ids(self):
        f = kql.search_function(kql.KqlNames("Docs", "DocId", "Embedding"), 3, 8, "2026-12-20T05:00:00Z")
        self.assertIn("join kind=leftanti (tail_ids) on id", f)           # updated rows: newest vector only
        self.assertIn("summarize arg_max(source_at, cluster_id, embedding) by id", f)
        self.assertIn("join kind=leftsemi (Docs | project id = tostring(DocId)", f)  # deleted rows never returned

    def test_delete_and_retention_commands(self):
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        self.assertIn(".delete table Docs_VecIndex_v2 records <| Docs_VecIndex_v2 | where id in (\"a\", \"b\")",
                      kql.delete_ids_command(n.index(2), ["a", "b"]))
        self.assertIn(".purge table Docs_VecIndex_v2 records in database DB",
                      kql.delete_ids_command(n.index(2), ["a"], purge=True, database="DB"))
        r = kql.copy_retention_commands(n, 2, '{"SoftDeletePeriod": "30.00:00:00", "Recoverability": "Enabled"}')
        self.assertEqual(len(r), 1)
        self.assertIn("Docs_VecIndex_v2 policy retention", r[0])
        self.assertEqual(kql.copy_retention_commands(n, 2, None), [])
        self.assertEqual(kql.version_of_table(n, "Docs_VecIndex_v12"), 12)

    # ---- recall
    def test_recall_excludes_the_query_itself(self):
        exact = np.array([[0, 1, 2]])
        approx = np.array([[0, 7, 8]])                  # only the query's own row was found
        self.assertAlmostEqual(recall_at_k(approx, exact, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(approx, exact, 2, exclude=[0]), 0.0)

    # ---- coordination
    def test_busy_lease_blocks_jobs(self):
        st = LeaseStore(self.x, holder="someone-else")
        with self.assertRaises(IndexBusyError):
            self.mgr(st).full_index(force=True)

    def test_lease_is_released_and_reentrant(self):
        st = LeaseStore(self.x)
        m = self.mgr(st)
        m.full_index(force=True)
        self.assertIsNone(st.holder)
        m.maintain()                                    # maintain -> incremental_index nests the lease
        self.assertIsNone(st.holder)

    def test_other_thread_cannot_reenter_manager_lease(self):
        st = LeaseStore(self.x)
        m = self.mgr(st)
        result = []

        def contend():
            try:
                with m._locked("contender"):
                    result.append("entered")
            except IndexBusyError:
                result.append("busy")

        with m._locked("original"):
            thread = threading.Thread(target=contend)
            thread.start()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, ["busy"])

    def test_first_build_does_not_replace_a_concurrently_activated_index(self):
        st = LeaseStore(self.x)
        m = self.mgr(st)
        competing = make_state(self.x, self.x[:4])
        competing.index_version = 9
        st.finalize_layout = lambda _: st.write_state(competing)
        with self.assertRaises(StaleStateError):
            m.full_index(force=True)
        self.assertIs(st.read_state(), competing)

    def test_lost_lease_prevents_publication_even_without_state_change(self):
        st = LeaseStore(self.x)
        m = self.mgr(st)
        st.finalize_layout = lambda _: setattr(st, "holder", "successor")
        with self.assertRaises(StaleStateError):
            m.full_index(force=True)
        self.assertIsNone(st.read_state())
        self.assertEqual(st.holder, "successor")

    def test_stale_state_is_not_written(self):
        st = LeaseStore(self.x)
        m = self.mgr(st)
        m.full_index(force=True)
        old = st.read_state()
        newer = IndexState.from_json(old.to_json())
        newer.index_version = old.index_version + 1
        st.state = newer                                # another job activated a newer version
        old.watermark = "2026-12-21T00:00:00Z"
        with self.assertRaises(StaleStateError):
            m._commit(old)
        self.assertEqual(st.read_state().index_version, newer.index_version)

    def test_new_version_is_above_every_existing_one(self):
        st = LeaseStore(self.x)
        m = self.mgr(st, keep_versions=1)
        st.versions[7] = {}                             # leftover tables of a failed build
        s = m.full_index(force=True)
        self.assertEqual(s.index_version, 8)
        self.assertNotIn(7, st.versions)                # older than keep_versions: cleaned up

    def test_sample_is_capped_before_collection(self):
        st = LeaseStore(self.x)
        asked = []
        orig = st.sample_source
        st.sample_source = lambda n, until=None: (asked.append(n), orig(n, until))[1]
        m = VectorIndexManager(st, IndexConfig(min_rows_for_index=100, nlist=16, validation_queries=50),
                               train_sample_max_bytes=2000 * 16 * 4, verbose=False)
        m.full_index(force=True)
        self.assertLessEqual(max(asked), 2000)

    def test_ingest_catch_up_runs_once(self):
        st = LeaseStore(self.x)
        m = self.mgr(st)
        s = m.full_index(force=True)
        st.assign_mode = "ingest"
        s.watermark = "2026-12-20T00:00:00Z"
        s.extra["policy_enabled_at"] = "2026-12-20T00:10:00Z"
        st.state = s
        st.capture_watermark = lambda: "2026-12-20T00:07:00Z"    # still inside the lag window
        m.incremental_index()
        m.incremental_index()
        self.assertEqual(len(st.ranges), 1)
        self.assertEqual(st.read_state().watermark, "2026-12-20T00:10:00Z")

    def test_unreadable_change_feed_triggers_rebuild(self):
        st = LeaseStore(self.x)
        m = self.mgr(st)
        v1 = m.full_index(force=True).index_version
        st.fail_next_incremental = ChangeFeedUnavailable("versions vacuumed")
        m.incremental_index()
        self.assertEqual(st.read_state().index_version, v1 + 1)
        self.assertIn("change_feed_unavailable", [a for a, _, _ in st.logs])



# --------------------------------------------------------------------------- round 3
import math
from fabric_search._indexing.state import IndexState as _IS, to_json
from fabric_search._indexing.stores import eventhouse as eh
from fabric_search._indexing.stores.spark_common import enable_arrow, to_pandas


class FakeKusto:
    """Records commands; answers the few queries collapse_duplicates and _partitioned send."""
    def __init__(self, dups, partitioned=False):
        self.dups, self.partitioned, self.cmds = list(dups), partitioned, []
        self.copied = self.dups.copy()
        self.copy_result = [{"HasErrors": False}]
        self.delete_result = [{"HasErrors": False}]
        self.remaining = 0
        self.repeat = False

    def run(self, q):
        if "getschema" in q:
            return [{"n": 1 if self.partitioned else 0}]
        if "summarize c = count() by id" in q:
            limit = int(q.split(" | take ")[-1].split(" ")[0])
            out = self.dups[:limit]
            if not self.repeat:
                del self.dups[:limit]
            return [{"id": i} for i in out]
        if q.startswith("print t = now()"):
            return [{"t": "2026-12-20T10:00:00Z"}]
        if "| where write_id ==" in q:
            marker = q.split('write_id == "', 1)[1].split('"', 1)[0]
            copy = next(c for c in self.cmds if f'write_id = "{marker}"' in c)
            return [{"id": i, "copies": 1} for i in self.copied if f'"{i}"' in copy]
        if q.endswith(" | count"):
            return [{"Count": self.remaining}]
        raise AssertionError(q)

    def manage(self, command):
        self.cmds.append(command)
        return self.delete_result if command.startswith(".delete") else self.copy_result


class TestRound3(unittest.TestCase):
    def test_invalid_latest_vector_suppresses_old_in_cdf(self):
        from fabric_search._indexing.stores import spark_lakehouse as lh

        class Column:
            def __init__(self, name, value=None):
                self.name, self.value = name, value or (lambda row: row.get(name))

            def __eq__(self, other):
                return Column(self.name, lambda row: self.value(row) == (other.value(row) if isinstance(other, Column)
                                                                          else other))

            def __ne__(self, other):
                return Column(self.name, lambda row: self.value(row) != other)

            def __or__(self, other):
                return Column(self.name, lambda row: self.value(row) or other.value(row))

            def __and__(self, other):
                return Column(self.name, lambda row: self.value(row) and other.value(row))

            def isin(self, values):
                return Column(self.name, lambda row: self.value(row) in values)

            def isNull(self):
                return self == None

            def isNotNull(self):
                return self != None

            def cast(self, _):
                return self

            def alias(self, name):
                return Column(name, self.value)

        class Frame:
            def __init__(self, rows):
                self.rows = rows

            def where(self, predicate):
                return Frame([row for row in self.rows if predicate.value(row)])

            def select(self, *cols):
                cols = [Column(c) if isinstance(c, str) else c for c in cols]
                return Frame([{c.name: c.value(row) for c in cols} for row in self.rows])

            def cache(self):
                return self

            def count(self):
                return len(self.rows)

            def unpersist(self):
                pass

            def alias(self, _):
                return self

            def __getitem__(self, name):
                return Column(name)

            def join(self, right, on, kind):
                if kind == "left_anti":
                    return Frame([row for row in self.rows if not any(
                        (row[on] == r[on] if isinstance(on, str) else on.value({**row, **r}))
                        for r in right.rows)])
                return Frame([row for row in self.rows if any(row[on] == r[on] for r in right.rows)])

            def unionByName(self, right):
                return Frame(self.rows + right.rows)

            def distinct(self):
                return Frame([row for i, row in enumerate(self.rows) if row not in self.rows[:i]])

        sidecar = {"invalid": [1, 0], "nulled": [1, 0], "deleted": [1, 0], "unrelated": [.8, .6]}

        class Target:
            def alias(self, _):
                return self

            def merge(self, frame, _):
                self.frame = frame
                return self

            def whenMatchedDelete(self):
                return self

            def execute(self):
                for row in self.frame.rows:
                    sidecar.pop(row["id"], None)

        sql, delta = ModuleType("pyspark.sql"), ModuleType("delta.tables")
        sql.functions = type("Functions", (), {
            "col": staticmethod(lambda key: Column(key.strip("`"))),
            "lit": staticmethod(lambda value: Column("", lambda _: value))})
        delta.DeltaTable = type("DeltaTable", (), {"forName": staticmethod(lambda *_: Target())})
        changes = Frame([{"id": "nulled", "embedding": None, "_change_type": "update_postimage"},
                         {"id": "invalid", "embedding": [0, 0], "_change_type": "update_postimage"},
                         {"id": "deleted", "embedding": [1, 0], "_change_type": "delete"}])
        from types import SimpleNamespace
        spark = SimpleNamespace(table=lambda _: Frame([{"id": k, "cluster_id": 0, "embedding": v}
                                                        for k, v in sidecar.items()]))
        st = lh.LakehouseStore(spark, "Docs")
        st._cached_source_version = lambda: 2
        st.load_centroids = lambda _: np.array([[1., 0.]])
        st._latest_changes = lambda *_: changes

        def assign(_spark, frame, *_):
            return Frame([row for row in frame.rows if row["embedding"] and any(row["embedding"])])

        def score(_spark, frame, _query, *_args, **_kwargs):
            import pandas as pd
            ranked = [(row["id"], row["embedding"][0], row["source"]) for row in frame.rows
                      if row["embedding"] and any(row["embedding"])]
            return pd.DataFrame(sorted(ranked, key=lambda r: -r[1])[:1], columns=["id", "score", "source"])

        with patch.dict(sys.modules, {"pyspark.sql": sql, "delta.tables": delta}), \
                patch.object(lh, "assign_dataframe", side_effect=assign), patch.object(lh, "score_dataframe", score):
            st._cached_state = lambda: SimpleNamespace(watermark="1", index_version=1, nprobe=1, dim=2)
            q = np.array([1., 0.])
            self.assertEqual(st.search(q, 1)["id"].tolist(), ["unrelated"])
            self.assertEqual(st._incremental(1, np.ones((1, 2)), "1", "2"), 0)
            st._cached_state = lambda: SimpleNamespace(watermark="2", index_version=1, nprobe=1, dim=2)
            self.assertEqual(st.search(q, 1)["id"].tolist(), ["unrelated"])
        self.assertEqual(sidecar, {"unrelated": [.8, .6]})
        self.assertIsNone(st._tail_cache)

    def test_lakehouse_publication_must_be_accepted_by_conditional_writer(self):
        from fabric_search._indexing.stores import spark_lakehouse as lh
        st = lh.LakehouseStore(None, "Docs")
        previous = make_state(np.ones((10, 2)), np.ones((2, 2)))
        candidate = IndexState.from_json(previous.to_json())
        candidate.index_version += 1
        candidate.status = "building"

        def reject(*_):
            raise StaleStateError("lost ownership at Delta commit")

        st._cas_state = reject
        st.write_state = lambda _: self.fail("a rejected publication must not append active state")
        with self.assertRaisesRegex(StaleStateError, "Delta commit"):
            st.publish_activation(candidate, previous, "expired")
        self.assertEqual(candidate.status, "building")

    def test_lakehouse_tail_unpersists_after_catchup(self):
        from fabric_search._indexing.stores.spark_lakehouse import LakehouseStore
        from types import SimpleNamespace
        sql = ModuleType("pyspark.sql")
        sql.functions = object()
        st = LakehouseStore(None, "Docs")
        st._cached_source_version = lambda: 2
        unpersisted = []
        cached = SimpleNamespace(unpersist=lambda: unpersisted.append(True))
        st._tail_cache = ((1, "1", 2), object(), object(), cached)
        with patch.dict(sys.modules, {"pyspark.sql": sql}):
            for watermark in ("2", "3"):
                self.assertEqual(st._tail(SimpleNamespace(watermark=watermark)), (None, None))
        self.assertIsNone(st._tail_cache)
        self.assertEqual(unpersisted, [True])

    def test_lakehouse_candidates_keep_delete_only_anti_join(self):
        from fabric_search._indexing.stores.spark_lakehouse import LakehouseStore
        from types import SimpleNamespace
        from unittest.mock import MagicMock, Mock

        sql = ModuleType("pyspark.sql")
        sql.functions = Mock()
        st = LakehouseStore(Mock(), "Docs")
        st.load_centroids = lambda _: np.array([[1., 0.]])
        idx, filtered, tail, changed = (MagicMock() for _ in range(4))
        st.spark.table.return_value.where.return_value = idx
        idx.join.return_value = filtered
        st._tail = lambda _: (tail, changed)  # logically empty vector frame, separate changed IDs
        with patch.dict(sys.modules, {"pyspark.sql": sql}):
            st.search_candidates(SimpleNamespace(index_version=1, nprobe=1), np.array([1., 0.]))
        self.assertEqual(idx.join.call_args.args[0], changed)
        self.assertEqual(idx.join.call_args.args[2], "left_anti")
        filtered.select.return_value.unionByName.assert_called_once()

    def test_eventhouse_interrupted_cutover_resumes_before_next_job(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", assign_mode="ingest", trusted_hosts=KUSTO_HOSTS)
        prev = make_state(np.ones((10, 2)), np.ones((2, 2)))
        prev.watermark = "2026-12-20T00:00:00Z"
        new = IndexState.from_json(prev.to_json())
        new.index_version = prev.index_version + 1
        new.status = "building"
        active, journal, commands = [prev], [], []
        held = ["first"]
        st.holds_lock = lambda owner: held == [owner]
        st.read_state = lambda: active[0]
        st._read_pending_publication = lambda: journal[-1] if journal and journal[-1].extra[
            "_publication_id"] != (active[0].extra or {}).get("_publication_id") else None
        st._key_cache[new.index_version] = True
        st._ordered_schema = lambda _: True
        st._historical_state = lambda _: None
        st.capture_watermark_now = lambda: "2026-12-20T00:05:00Z"

        def record(state):
            snapshot = IndexState.from_json(state.to_json())
            if state.status == "publishing":
                journal.append(snapshot)
            else:
                active[0] = snapshot

        def command(c):
            commands.append(c)
            if len(commands) == 4:  # search switched; search-rows DDL did not
                raise RuntimeError("injected DDL failure")

        st.write_state = record
        st.cmd = command
        with self.assertRaisesRegex(RuntimeError, "injected DDL failure"):
            st.publish_activation(new, prev, "first")
        self.assertEqual(len(journal), 1)
        self.assertEqual(active[0].index_version, prev.index_version)
        self.assertIn("cluster_key = tostring", commands[0], "partitioned writes keep their schema")
        self.assertIn(st.names.search_fn + "(", commands[2])
        self.assertNotIn("cluster_key", commands[2])

        held[:] = ["successor"]
        st.recover_publication("successor")
        self.assertEqual(active[0].index_version, new.index_version)
        self.assertEqual(len(journal), 1)
        self.assertTrue(any("policy update" in c for c in commands[4:]))
        self.assertNotIn("cluster_key", commands[6], "recovered search still uses numeric probes")
        self.assertIsNone(st._read_pending_publication())

    def test_eventhouse_nontransactional_policy_cannot_skip_replay(self):
        st = LeaseStore(blobs(2000, 8, 20))
        st.assign_mode = "ingest"
        st.requires_ingest_replay = True
        mgr = VectorIndexManager(st, IndexConfig(nlist=16, min_rows_for_index=10), verbose=False)
        s = mgr.full_index()
        s.extra["policy_enabled_at"] = "2026-12-20T00:05:00Z"
        st.capture_watermark = lambda: "2026-12-20T00:10:00Z"
        st.fail_next_incremental = RuntimeError("unverified assignment")
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            mgr.incremental_index()
        self.assertEqual(st.read_state().watermark, "2026-12-20T00:00:00Z")
        mgr.incremental_index()
        self.assertEqual(st.ranges, [("2026-12-20T00:00:00Z", "2026-12-20T00:10:00Z")])
        self.assertEqual(st.read_state().watermark, "2026-12-20T00:10:00Z")

    def test_eventhouse_replay_rejects_unconfirmed_writes(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        st._key_cache[1] = False
        marker = "2026-12-20T00:00:01.000000Z"
        st.capture_watermark_now = lambda: marker
        st._spark_read = lambda _: None
        st._require_ordered_schema = lambda _: None
        expected = ["one", "two"]

        class Out:
            def count(self):
                return len(expected)

            def cache(self):
                return self

            def withColumn(self, name, value):
                if name == "write_id":
                    self.marker = value
                return self

            def select(self, *columns):
                return self

            def where(self, predicate):
                return self

            def take(self, limit):
                return []

            def unpersist(self):
                pass

        sql = ModuleType("pyspark.sql")
        sql.functions = type("Functions", (), {"to_json": staticmethod(lambda value: value),
                                                "to_timestamp": staticmethod(lambda value: value),
                                                "lit": staticmethod(lambda value: value)})
        out, landed = Out(), []
        st._assignment_source = lambda *_: out
        st._spark_write = lambda df, *_, **__: landed.append("one")

        def visible_count(q):
            self.assertIn(st.names.index(1), q)
            if "write_id ==" in q:
                self.assertIn(out.marker, q)
            return [{"Count": len(landed)}]

        st.query = visible_count
        with patch.dict(sys.modules, {"pyspark.sql": sql}), patch.object(eh, "assign_dataframe", return_value=out):
            with self.assertRaisesRegex(RuntimeError, "confirmed 1 of 2"):
                st.assign_and_write(1, np.ones((1, 2)), "2026-12-20T00:00:00Z", marker)
        self.assertIsNotNone(getattr(out, "marker", None))

    def test_eventhouse_source_revision_drives_replay_policy_search_and_compaction(self):
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        replay = kql.source_rows_query(n, "2026-12-20T00:00:00Z", "2026-12-20T01:00:00Z")
        self.assertIn("format_datetime(_it,", replay)
        self.assertIn("arg_max(source_at, embedding, variants) by id", replay)
        self.assertIn("summarize variants = count()", replay)
        self.assertNotIn("materialize(", replay)
        validation, ordered = replay.split(";\nunion ", 1)
        self.assertIn("isnull(ingestion_time())", validation)
        self.assertIn("take 1", validation)
        self.assertNotIn("todynamic(Embedding)", validation)
        self.assertIn("_it > datetime(2026-12-20T00:00:00Z)", ordered)
        self.assertIn("_it <= datetime(2026-12-20T01:00:00Z)", ordered)
        assign = kql.assign_function(n, 1)
        self.assertLess(assign.index("arg_max(source_at"), assign.index("join kind=inner"))
        search = kql.search_function(n, 1, 2, "2026-12-20T00:00:00Z")
        self.assertLess(search.index("arg_max(source_at, cluster_id, embedding)"),
                        search.rindex("| where cluster_id in (probes)"))
        copy = kql.copy_latest_rows_command(n, 1, ["doc"], cutoff_iso="2026-12-20T01:00:00Z",
                                            watermark_iso="2026-12-20T00:00:00Z",
                                            write_id="compact-1")
        self.assertIn("arg_max(source_at, cluster_id, embedding)", copy)
        self.assertIn('source_at, write_id = "compact-1"', copy)

    def test_eventhouse_large_probe_candidates_use_join_before_revision_filter_and_scoring(self):
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        for partitioned in (False, True):
            for include_tail in (False, True):
                with self.subTest(partitioned=partitioned, include_tail=include_tail):
                    search = kql.search_function(n, 1, 8, "2026-12-20T01:00:00Z",
                                                 include_tail=include_tail, partitioned=partitioned)
                    indexed = search.split("let indexed = ", 1)[1].split("let cand =", 1)[0]
                    self.assertNotIn("id in (Docs_VecIndex_v1", indexed)
                    if include_tail:
                        self.assertNotIn("id !in (tail_ids)", indexed)
                    self.assertLess(indexed.index("join kind=leftsemi"),
                                    indexed.index("summarize arg_max(source_at"))
                    self.assertLess(indexed.index("summarize arg_max(source_at"),
                                    indexed.rindex("cluster_id in (probes)"))
                    self.assertLess(indexed.rindex("cluster_id in (probes)"),
                                    indexed.index("extend score ="))

    def test_spark_assignment_keeps_full_precision_revision_on_the_correct_vector(self):
        import pandas as pd
        from fabric_search._indexing.stores.spark_common import assign_dataframe

        class Frame:
            def __getitem__(self, name): return self
            def cast(self, dtype): return self
            def alias(self, name): return self
            def select(self, *cols): return self
            def mapInPandas(self, assign, schema):
                self.schema = schema
                return next(assign(iter([pd.DataFrame({
                    "id": ["same", "discard", "same"], "embedding": ["[0,1]", "[0,0]", "[1,0]"],
                    "source_at": ["2026-12-20T00:00:00.1234568", "2026-12-20T00:00:02.0000000",
                                  "2026-12-20T00:00:00.1234567"]})])))

        ctx = type("SparkContext", (), {"broadcast": lambda _, value: type("Broadcast", (), {"value": value})()})
        spark = type("Spark", (), {"sparkContext": ctx()})()
        frame = Frame()
        assigned = assign_dataframe(spark, frame, np.eye(2, dtype="float32"), source_order=True)
        self.assertEqual(list(zip(assigned.cluster_id, assigned.source_at)),
                         [(1, "2026-12-20T00:00:00.1234568"), (0, "2026-12-20T00:00:00.1234567")])

    def test_spark_cosine_assignment_and_tail_agree_for_extreme_finite_vectors(self):
        from types import SimpleNamespace
        import pandas as pd
        from fabric_search._indexing.stores.spark_common import assign_dataframe, score_dataframe

        class Frame:
            def __getitem__(self, name): return self
            def cast(self, dtype): return self
            def alias(self, name): return self
            def select(self, *cols): return self
            def mapInPandas(self, fn, schema):
                self.result = pd.concat(list(fn(iter([self.data]))) or [pd.DataFrame()])
                return self
            def orderBy(self, col): return self
            def limit(self, n): return self
            def toPandas(self): return self.result
            score = SimpleNamespace(desc=lambda: None)

        tiny, huge = np.finfo(np.float32).smallest_subnormal, np.finfo(np.float32).max
        spark = SimpleNamespace(sparkContext=SimpleNamespace(broadcast=lambda value: SimpleNamespace(value=value)))
        f = Frame()
        f.data = pd.DataFrame({"id": ["tiny", "huge", "zero", "inf"], "embedding": [
            [tiny, tiny], [huge, huge], [0, 0], [np.inf, 0]], "raw": [True] * 4})
        indexed = assign_dataframe(spark, f, np.eye(2, dtype=np.float32)).result
        self.assertEqual(indexed.get("id", pd.Series(dtype=str)).tolist(), ["tiny", "huge"])
        f.data = pd.concat([f.data, indexed.assign(raw=False, id=["indexed-tiny", "indexed-huge"])])
        hits = score_dataframe(spark, f, np.array([huge, huge], np.float32), 4, normalize_col="raw")
        self.assertEqual(set(hits["id"]), {"tiny", "huge", "indexed-tiny", "indexed-huge"})
        np.testing.assert_allclose(hits["score"], 1, atol=1e-6)

    def test_eventhouse_conflicting_source_revision_fails_before_assignment(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        st._require_ordered_schema = lambda _: None

        class Source:
            def count(self): return 1
            def cache(self): return self
            def where(self, predicate):
                self.predicate = predicate
                return self
            def take(self, limit):
                self.assertion()
                return [{"id": "same", "variants": 2, "source_at": "2026-12-20T00:05:00.1234567"}]
            def unpersist(self): pass
            def assertion(self):
                if "variants > 1" not in self.predicate:
                    raise AssertionError(self.predicate)

        st._spark_read = lambda _: Source()
        st.capture_watermark_now = lambda: self.fail("ambiguous source reached the write phase")
        with patch.dict(sys.modules, {"pyspark.sql": ModuleType("pyspark.sql")}), \
                patch.object(eh, "assign_dataframe") as assign:
            sys.modules["pyspark.sql"].functions = None
            with self.assertRaisesRegex(RuntimeError, "cannot order source revisions"):
                st.assign_and_write(1, np.ones((1, 2)), "2026-12-20T00:00:00Z", "2026-12-20T01:00:00Z")
            assign.assert_not_called()

    def _quarantine(self, total, assigned):
        """assign_and_write over a fake source of ids 0..total-1 where only the first `assigned` have valid vectors."""
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        st._require_ordered_schema = lambda _: None
        st._partitioned = lambda _: False

        class Frame:
            def __init__(self, ids): self.ids = list(ids)
            def cache(self): return self
            def count(self): return len(self.ids)
            def where(self, predicate): return self
            def take(self, limit): return []
            def unpersist(self): pass
            def withColumn(self, *_): return self
            def select(self, *_): return self
            def join(self, other, on, how):
                assert (on, how) == ("id", "left_anti")
                return Frame(i for i in self.ids if i not in set(other.ids))
            def collect(self): return [{"id": i} for i in self.ids]

        st._assignment_source = lambda *_: Frame(str(i) for i in range(total))
        written, commands, logs = [], [], []
        st._spark_write = lambda df, *_, **__: written.extend(df.ids)
        st.cmd_rows = lambda c: commands.append(c) or []
        st.query = lambda q: [{"Count": len(written) if "write_id" in q else 0}]
        st.log = lambda action, version, details: logs.append((action, details))
        self._assigned = Frame(str(i) for i in range(assigned))
        run = lambda after: st.assign_and_write(1, np.ones((1, 2)), after, "2026-12-20T01:00:00Z")
        return run, written, commands, logs

    def test_eventhouse_sets_invalid_vectors_aside_and_removes_their_old_rows(self):
        for after in ("2026-12-20T00:00:00Z", None):
            with self.subTest(after=after):
                run, written, commands, logs = self._quarantine(5, 3)
                sql = ModuleType("pyspark.sql")
                sql.functions = type("F", (), {n: staticmethod(lambda value: value) for n in ("to_json", "lit")})
                with patch.dict(sys.modules, {"pyspark.sql": sql}), \
                        patch.object(eh, "assign_dataframe", return_value=self._assigned), \
                        self.assertWarnsRegex(RuntimeWarning, "2 source rows have an invalid vector.*'3', '4'"):
                    self.assertEqual(run(after), 3)
                self.assertEqual(written, ["0", "1", "2"])
                self.assertEqual(logs, [("invalid_vectors_skipped", {"count": 2, "ids": ["3", "4"]})])
                if after is None:                            # a new version holds no older rows
                    self.assertEqual(commands, [])
                else:                                        # a newer revision written meanwhile must survive
                    self.assertEqual(len(commands), 1)
                    self.assertTrue(commands[0].startswith(".delete table Docs_VecIndex_v1 records"))
                    self.assertIn('id in ("3", "4") and todatetime(source_at) <= datetime(2026-12-20T01:00:00', commands[0])

    def test_eventhouse_refuses_when_too_many_vectors_are_invalid(self):
        run, written, commands, logs = self._quarantine(300, 150)
        sql = ModuleType("pyspark.sql")
        sql.functions = None
        with patch.dict(sys.modules, {"pyspark.sql": sql}), \
                patch.object(eh, "assign_dataframe", return_value=self._assigned), \
                self.assertRaisesRegex(RuntimeError, "could assign only 150 of 300 latest"):
            run("2026-12-20T00:00:00Z")
        self.assertEqual((written, commands, logs), ([], [], []))

    def test_to_json_writes_null_for_nan_and_inf(self):
        s = to_json({"a": float("nan"), "b": [float("inf"), 1.5], "c": np.float32("nan"), "d": np.int64(3)})
        self.assertNotIn("NaN", s)
        self.assertNotIn("Infinity", s)
        self.assertEqual(__import__("json").loads(s), {"a": None, "b": [None, 1.5], "c": None, "d": 3})
        st = _IS(index_version=1, status="active", metric="cosine", nlist=4, nprobe=2, dim=8, backend="b",
                 built_at="2026-12-20T00:00:00Z", rows_at_build=10, baseline_mse=float("nan"),
                 baseline_recall=float("nan"), watermark="0")
        self.assertIn('"baseline_recall": null', st.to_json())

    def test_check_cluster_uri(self):
        self.assertEqual(eh.check_cluster_uri("https://X.kusto.fabric.microsoft.com:443/", KUSTO_HOSTS), KUSTO)
        for bad in ("http://x.kusto.fabric.microsoft.com", "https://other.kusto.fabric.microsoft.com",
                    "https://evil.example.com", "https://u:p@x.kusto.fabric.microsoft.com", "",
                    KUSTO + "/path", KUSTO + "?", KUSTO + "#", KUSTO + ":8443"):
            with self.assertRaises(ValueError, msg=bad):
                eh.check_cluster_uri(bad, KUSTO_HOSTS)
        self.assertEqual(eh.check_cluster_uri("https://adx.contoso.internal", ["adx.contoso.internal"]),
                         "https://adx.contoso.internal")
        with self.assertRaisesRegex(ValueError, "explicitly approved"):
            eh.EventhouseStore(None, KUSTO, "db", "Docs", token_provider=lambda: self.fail("provider must not run"))

    def test_eventhouse_requests_only_the_operator_approved_audience(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        token = Mock(return_value="fixture")
        runtime = SimpleNamespace(credentials=SimpleNamespace(getToken=token))
        with patch.dict(sys.modules, notebookutils=runtime):
            store = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
            self.assertEqual(store.check_token()["audience_requested"], KUSTO)
            token.assert_called_once_with(KUSTO)
            token.reset_mock()
            token.side_effect = [RuntimeError("scoped audience unavailable"), "fixture"]
            with self.assertRaisesRegex(RuntimeError, "could not get an Eventhouse token"):
                store.check_token()
            token.assert_called_once_with(KUSTO)
            token.reset_mock()
            token.side_effect = [RuntimeError("scoped audience unavailable"), "fixture"]
            store = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS,
                                       allow_generic_kusto_audience=True)
            self.assertEqual(store.check_token()["audience_requested"], "kusto")
            self.assertEqual([c.args for c in token.call_args_list], [(KUSTO,), ("kusto",)])
            token.reset_mock()
            for scope in ("kusto", "https://other.kusto.fabric.microsoft.com"):
                with self.subTest(scope=scope), self.assertRaises(ValueError):
                    eh.EventhouseStore(None, KUSTO, "db", "Docs", token_audience=scope, trusted_hosts=KUSTO_HOSTS)
            token.assert_not_called()

    def test_partitioned_kql(self):
        n = kql.KqlNames("Docs", "DocId", "Embedding")
        cmds = kql.version_table_commands(n, 2, partitioned=True)
        self.assertTrue(any("cluster_key:string" in c for c in cmds))
        pol = [c for c in cmds if "policy partitioning" in c][0]
        self.assertIn('"ColumnName": "cluster_key"', pol)
        self.assertIn('"Kind": "Hash"', pol)
        self.assertFalse(any("cluster_key" in c for c in kql.version_table_commands(n, 2)))
        for ordered in (True, False):
            f = kql.search_function(n, 2, 8, "2026-01-01T00:00:00Z", partitioned=True, ordered=ordered)
            self.assertNotIn("cluster_key", f)
            self.assertIn("cluster_id in (probes)", f)
            if ordered:
                revision = f.index("summarize arg_max(source_at, cluster_id, embedding)")
                self.assertLess(f.index("cluster_id in (probes)"), revision)
                self.assertLess(revision, f.rindex("cluster_id in (probes)"))
        self.assertIn("cluster_key = tostring(toint(cluster_id))", kql.assign_function(n, 2, partitioned=True))

    def test_collapse_duplicates_commands(self):
        k = FakeKusto(["a", "b"])
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", "DocId", "Embedding",
                                token_provider=lambda: "t", trusted_hosts=KUSTO_HOSTS)
        st.query = k.run
        st.cmd = k.cmds.append
        st.cmd_rows = k.manage
        st._require_ordered_schema = lambda _: None
        state = make_state(np.ones((10, 2)), np.ones((2, 2)))
        st.read_state = lambda: state
        state.index_version, state.watermark = 1, "2026-12-20T09:00:00Z"
        st._key_cache[1] = False
        self.assertEqual(st.collapse_duplicates(1), 2)
        copy, delete = k.cmds
        self.assertTrue(copy.startswith(".set-or-append Docs_VecIndex_v1 <|"))
        self.assertIn('where id in ("a", "b")', copy)
        self.assertIn("arg_max(source_at, cluster_id, embedding) by id", copy)
        self.assertTrue(delete.startswith(".delete table Docs_VecIndex_v1 records <|"))
        self.assertIn("ingestion_time() < datetime(2026-12-20T10:00:00", delete)
        self.assertIn("todatetime(source_at) <= datetime(2026-12-20T09:00:00", copy)
        self.assertIn("todatetime(source_at) <= datetime(2026-12-20T09:00:00", delete)
        self.assertEqual(st.collapse_duplicates(1), 0)

    def test_duplicate_compaction_limits_batches_and_checks_delete(self):
        for mode, error, commands in (("bounded", None, 2), ("no-progress", "not confirmed", 2),
                                       ("delete-error", "delete returned", 2), ("repeated", "repeated", 2)):
            with self.subTest(mode=mode):
                k = FakeKusto(["a", "b"])
                k.remaining = int(mode == "no-progress")
                k.repeat = mode == "repeated"
                if mode == "delete-error":
                    k.delete_result = [{"HasErrors": True}]
                st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
                st.query, st.cmd_rows = k.run, k.manage
                st._require_ordered_schema = lambda _: None
                st._key_cache[1] = False
                state = make_state(np.ones((10, 2)), np.ones((2, 2)))
                state.index_version, state.watermark = 1, "2026-12-20T09:00:00Z"
                st.read_state = lambda: state
                if error:
                    with self.assertRaisesRegex(RuntimeError, error):
                        st.collapse_duplicates(1, batch=1, max_batches=2)
                else:
                    self.assertEqual(st.collapse_duplicates(1, batch=1, max_batches=1), 1)
                    self.assertEqual(k.dups, ["b"])
                self.assertEqual(len(k.cmds), commands)

    def test_collapse_duplicates_keeps_all_originals_on_copy_error_or_partial_visibility(self):
        for result, visible, reason in (([{"HasErrors": True}], ["a", "b"], "ingestion error"),
                                        ([{"HasErrors": False}], ["a"], "confirmed")):
            with self.subTest(reason=reason):
                k = FakeKusto(["a", "b"])
                k.copy_result, k.copied = result, visible
                st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
                st.query, st.cmd, st.cmd_rows = k.run, k.cmds.append, k.manage
                st._require_ordered_schema = lambda _: None
                st._key_cache[1] = False
                state = make_state(np.ones((10, 2)), np.ones((2, 2)))
                state.index_version, state.watermark = 1, "2026-12-20T09:00:00Z"
                st.read_state = lambda: state
                with self.assertRaisesRegex(RuntimeError, reason):
                    st.collapse_duplicates(1)
                self.assertFalse(any(c.startswith(".delete") for c in k.cmds))

    def test_explicit_eventhouse_rollback_journals_a_previously_published_generation(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        old = make_state(np.ones((10, 2)), np.ones((2, 2)))
        old.watermark = "2026-12-20T00:00:00Z"
        old.nprobe = 2
        newer = IndexState.from_json(old.to_json())
        newer.index_version += 1
        active, held, journal, commands = [newer], [], [], []
        st.read_state = lambda: active[0]
        st.acquire_lock = lambda owner, op, ttl: not held and (held.append(owner) or True)
        st.holds_lock = lambda owner: held == [owner]
        st.release_lock = lambda owner: held.remove(owner)
        st._historical_state = lambda v: old if v == old.index_version else None
        st._ordered_schema = lambda _: True
        st._rollback_centroids = lambda _: np.ones((2, 2))
        st._check_retained_index = lambda _: None
        st.cmd_rows = lambda _: [{"TableName": st.names.index(old.index_version)},
                                 {"TableName": st.names.centroids(old.index_version)}]
        st._read_pending_publication = lambda: journal[-1] if journal and journal[-1].extra[
            "_publication_id"] != (active[0].extra or {}).get("_publication_id") else None
        st._key_cache[old.index_version] = False
        st._key_cache[old.index_version - 1] = False
        st.cmd = commands.append

        def record(state):
            self.assertTrue(held)
            snapshot = IndexState.from_json(state.to_json())
            if state.status == "publishing":
                journal.append(snapshot)
            else:
                active[0] = snapshot

        st.write_state = record
        with self.assertRaises(StaleStateError):
            st.publish_activation(old, newer, "job")
        with self.assertRaisesRegex(StaleStateError, "previously published"):
            st.activate(IndexState.from_json({**vars(old), "index_version": old.index_version - 1}), newer)
        requested = IndexState.from_json(old.to_json())
        requested.watermark = "2026-01-01T00:00:00Z"
        st.activate(requested, newer)
        self.assertIsNone(st._read_pending_publication())
        self.assertEqual((len(journal), active[0].index_version, held), (1, old.index_version, []))
        self.assertEqual((active[0].watermark, requested.watermark), (old.watermark, old.watermark))
        self.assertIn(st.names.index(old.index_version), commands[0])
        later = IndexState.from_json(newer.to_json())
        later.watermark = "2026-12-21T00:00:00Z"
        st._historical_state = lambda v: later if v == later.index_version else None
        st.cmd_rows = lambda _: [{"TableName": st.names.index(later.index_version)},
                                 {"TableName": st.names.centroids(later.index_version)}]
        st.activate(newer, active[0])
        self.assertEqual((active[0].watermark, newer.watermark), (later.watermark, later.watermark))

    def test_retention_keeps_published_predecessor_across_generation_gap(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        active = make_state(np.ones((10, 2)), np.ones((2, 2)))
        active.index_version = 9
        st.read_state = lambda: active
        st.holds_lock = lambda owner: owner == "held"
        st.list_versions = lambda: [3, 5, 8, 9]  # v8 failed, not published
        st._read_pending_publication = lambda: None
        mgr = VectorIndexManager(st, keep_versions=2, verbose=False)
        mgr._owner = "held"
        st.published_versions = lambda: [3, 5, 9]
        dropped = []
        st.drop_retained_version = lambda version, *_: dropped.append(version)
        mgr._drop_old(9)
        self.assertEqual(dropped, [3])
        dropped.clear()
        st.published_versions = lambda: None
        mgr._drop_old(9)
        st.published_versions = lambda: [3, 5]  # active absent from the inventory
        mgr._drop_old(9)
        self.assertEqual(dropped, [])

    def test_eventhouse_rollback_checks_complete_retained_target_before_writing(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        old = make_state(np.ones((10, 2)), np.ones((2, 2)))
        old.watermark = "2026-12-20T00:00:00Z"
        old.nprobe = 2
        new = IndexState.from_json(old.to_json())
        new.index_version += 1
        st.acquire_lock = lambda *_: True
        st.release_lock = lambda *_: None
        st.holds_lock = lambda *_: True
        st.read_state = lambda: new
        st._read_pending_publication = lambda: None
        st._historical_state = lambda _: old
        st._ordered_schema = lambda _: True
        writes = []
        st.write_state = writes.append
        tables = [st.names.index(old.index_version), st.names.centroids(old.index_version)]
        for found in ([tables[0]], tables):
            st.cmd_rows = lambda _: [{"TableName": t} for t in found]
            st._rollback_centroids = lambda _: np.ones((1, 2))
            with self.assertRaises(StaleStateError):
                st.activate(old, new)
        st._rollback_centroids = lambda _: np.ones((2, 2))
        st.query = lambda _: []
        with self.assertRaisesRegex(StaleStateError, "no verifiable coverage"):
            st.activate(old, new)
        self.assertEqual(writes, [])

    def test_eventhouse_incomplete_historical_coverage_blocks_rollback_but_not_pruning(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        old = make_state(np.ones((10, 2)), np.ones((2, 2)), nprobe=2)
        old.index_version, old.watermark = 5, "2026-12-20T00:00:00Z"
        active = IndexState.from_json(old.to_json())
        active.index_version = 9
        tables = [table for v in (5, 9) for table in (st.names.centroids(v), st.names.index(v))]
        st.read_state = lambda: active
        st.acquire_lock, st.holds_lock, st.release_lock = lambda *_: True, lambda *_: True, lambda *_: None
        st._historical_state = {5: old, 9: active}.get
        st._read_pending_publication = lambda: None
        st._rollback_centroids = lambda _: np.ones((2, 2))
        st._ordered_schema = lambda _: True
        st.cmd_rows = lambda c: [{"TableName": t} for t in tables if c.startswith(
            ".show tables | where TableName startswith") or f'"{t}"' in c]
        st.query = lambda c: ([{"index_version": 5}, {"index_version": 9}] if "distinct index_version" in c
                              else [{"id": "single-surviving-row"}])
        effects = []
        st.cmd = st.write_state = effects.append
        self.assertEqual(st.published_versions(), [5, 9])
        with self.assertRaisesRegex(StaleStateError, "coverage"):
            st.activate(old, active)
        with self.assertRaisesRegex(StaleStateError, "active index"):
            st.drop_version(9)
        with self.assertRaisesRegex(StaleStateError, "unpublished"):
            st.drop_version(7)
        req = IndexState.from_json(active.to_json())
        req.status = "building"
        st.read_state = lambda: old
        with self.assertRaisesRegex(StaleStateError, "freshly built unpublished"):
            st.publish_activation(req, old, "operator")
        self.assertEqual(effects, [])
        st.read_state = lambda: active
        st._read_pending_publication = lambda: active
        with self.assertRaisesRegex(StaleStateError, "pending"):
            st.drop_version(5)
        self.assertEqual(effects, [])
        st._read_pending_publication = lambda: None
        st.drop_version(5)
        self.assertEqual(effects, [".drop table Docs_VecIndex_v5 ifexists", ".drop table Docs_VecCentroids_v5 ifexists",
                                   f".drop function {st.names.assign_fn(5)} ifexists"])

    def test_eventhouse_retention_refuses_lease_loss_after_inventory(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        active = make_state(np.ones((10, 2)), np.ones((2, 2)))
        active.index_version = 9
        st.read_state = lambda: active
        st.holds_lock = lambda _: False
        st.list_versions = lambda: [3, 5, 9]
        st.published_versions = lambda: [3, 5, 9]
        mgr = VectorIndexManager(st, verbose=False)
        mgr._owner = "lost"
        st.drop_retained_version = lambda *_: self.fail("a lost lease must not drop a generation")
        with self.assertRaises(StaleStateError):
            mgr._drop_old(9)

    def test_legacy_rollback_refuses_unordered_duplicates(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        old = make_state(np.ones((10, 2)), np.ones((2, 2)))
        old.watermark, old.nprobe = "2026-12-20T00:00:00Z", 2
        st._rollback_centroids = lambda _: np.ones((2, 2))
        st._check_retained_index = lambda _: None
        st._ordered_schema = lambda _: False
        st.cmd_rows = lambda _: [{"TableName": st.names.index(old.index_version)},
                                 {"TableName": st.names.centroids(old.index_version)}]
        st.query = lambda _: [{"id": "ambiguous"}]
        with self.assertRaisesRegex(StaleStateError, "unordered duplicate IDs"):
            st._check_rollback_target(old)

    def test_long_job_renews_its_lease_and_stops_when_it_is_lost(self):
        st = LeaseStore(blobs(100, 4, 5))
        renewed = []
        st.renew_lock = lambda owner, op, ttl: renewed.append((owner == st.holder, op, ttl)) or st.holds_lock(owner)
        m = VectorIndexManager(st, verbose=False, lock_ttl_minutes=8)
        self.assertEqual(m._heartbeat_seconds, 120)
        m._heartbeat_seconds = 0.01
        with m._locked("job"):
            deadline = time.monotonic() + 10
            while len(renewed) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertGreaterEqual(len(renewed), 3)
        self.assertEqual(set(renewed), {(True, "job", 8)})
        count = len(renewed)
        time.sleep(0.05)
        self.assertEqual(len(renewed), count)                # no renewal after release
        self.assertFalse([t for t in threading.enumerate() if t.name == "vecindex-lease"])
        with self.assertRaises(StaleStateError), m._locked("job"):
            st.holder = "someone else"
            m._check_lease()

    def test_eventhouse_renewal_extends_only_a_held_lease(self):
        st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS)
        sent, holder = [], ["me"]
        st.cmd_rows = lambda c: sent.append(c) or []
        st.query = lambda _: [{"owner": holder[0]}]
        self.assertTrue(st.renew_lock("me", "full_index", 240))
        self.assertEqual(len(sent), 1)
        self.assertIn("now() + 240m", sent[0])
        holder[0] = "other"
        self.assertFalse(st.renew_lock("me", "full_index", 240))
        self.assertEqual(len(sent), 1)

    def test_watermark_lag_from_config_reaches_the_store(self):
        def lag(**cfg):
            st = eh.EventhouseStore(None, KUSTO, "db", "Docs", trusted_hosts=KUSTO_HOSTS, watermark_lag_minutes=9)
            VectorIndexManager(st, IndexConfig(**cfg), verbose=False)
            return st.lag
        self.assertEqual((lag(), lag(watermark_lag_minutes=2)), (9, 2))

    def test_tune_nprobe_logs_the_new_value(self):
        from types import SimpleNamespace
        from fabric_search._indexing import manager as mod
        st = MemoryStore(blobs(3000, 16, 30))
        m = VectorIndexManager(st, IndexConfig(nlist=16, min_rows_for_index=10, validation_queries=20), verbose=False)
        old = m.full_index().nprobe
        decision = SimpleNamespace(action="tune_nprobe", new_nprobe=old + 3, reasons=[], warnings=[], as_dict=dict)
        with patch.object(mod, "decide_reindex", return_value=decision):
            m.maintain(run_incremental=False)
        self.assertEqual(st.read_state().nprobe, old + 3)
        self.assertEqual([d for a, _, d in st.logs if a == "tune_nprobe"], [{"nprobe": old + 3, "previous": old}])

    def test_source_sample_leaves_malformed_vectors_out(self):
        import pandas as pd
        from fabric_search._indexing.stores.spark_common import collect_sample
        keep, x = collect_sample(pd.DataFrame({"embedding": ["[1,2]", "[1]", None, "oops", "[3,4]", '["a",1]', "[[1,2]]"]}))
        self.assertEqual((keep.tolist(), x.tolist()), ([True, False, False, False, True, False, False], [[1, 2], [3, 4]]))
        self.assertEqual(collect_sample(pd.DataFrame({"embedding": []}))[1].shape, (0, 0))

    def test_parse_iso_accepts_kusto_and_utc_forms_on_every_python(self):
        from datetime import datetime, timezone
        from fabric_search._indexing.state import parse_iso
        want = datetime(2026, 12, 20, 1, 2, 3, 123456, timezone.utc)
        for s in ("2026-12-20T01:02:03.1234567Z", "2026-12-20T01:02:03.123456+00:00"):
            self.assertEqual(parse_iso(s), want)
        self.assertEqual(parse_iso("2026-12-20T01:02:03.5Z").microsecond, 500000)
        with self.assertRaises(ValueError):
            parse_iso("yesterday")

    def test_maintain_reports_collapsed_duplicates(self):
        x = blobs(3000, 16, 30)
        st = MemoryStore(x)
        st.collapse_duplicates = lambda v: 4
        m = VectorIndexManager(st, IndexConfig(nlist=16, min_rows_for_index=10, validation_queries=20),
                               ReindexPolicy(min_hours_between_reindex=0), verbose=False)
        m.full_index(force=True)
        self.assertEqual(m.maintain(run_incremental=False)["duplicate_ids_compacted"], 4)

    def test_to_pandas_enables_arrow_once(self):
        class Conf(dict):
            def get(self, k, d=None):
                return super().get(k, d)
            def set(self, k, v):
                self[k] = v
        class Spark:
            conf = Conf()
        class DF:
            sparkSession = Spark()
            calls = 0
            def toPandas(self):
                DF.calls += 1
                return "pdf"
        self.assertEqual(to_pandas(DF()), "pdf")
        self.assertEqual(DF.sparkSession.conf["spark.sql.execution.arrow.pyspark.enabled"], "true")
        self.assertEqual(DF.sparkSession.conf["spark.sql.execution.arrow.pyspark.fallback.enabled"], "true")
        class Locked:
            class conf:
                @staticmethod
                def get(k, d=None):
                    raise RuntimeError("locked")
        self.assertFalse(enable_arrow(Locked()))


class TestPinActions(unittest.TestCase):
    def test_rewrites_tags_to_shas_and_keeps_tag_comment(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
        import pin_actions as P
        text = ("steps:\n"
                "      - uses: actions/checkout@v4\n"
                "      - uses: azure/login@v2           # OIDC\n"
                "        uses: PyO3/maturin-action@v1\n"
                "      - uses: ./local-action\n"
                "      - uses: actions/setup-python@" + "a" * 40 + " # v5\n")
        calls = []
        new, changes = P.pin_text(text, lambda r, ref: calls.append((r, ref)) or ("%040x" % len(calls)), {})
        self.assertEqual(len(changes), 3)
        self.assertIn("uses: actions/checkout@" + "%040x" % 1 + " # v4\n", new)
        self.assertIn("uses: azure/login@" + "%040x" % 2 + " # v2\n", new)
        self.assertIn("./local-action", new)
        self.assertEqual(P.unpinned(new), [])
        self.assertEqual(len(P.unpinned(text)), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
