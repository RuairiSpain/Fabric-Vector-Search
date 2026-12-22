"""Integration test: FastLakehouseStore + DeltaRsIO against real Delta tables in a local folder.

Needs `deltalake`, `duckdb` and `pyarrow` (pip install -e .[dev]); skipped otherwise. CI runs it on
every pull request, so the Arrow <-> NumPy conversions, delta-rs MERGE / DELETE / CDF and the
DuckDB reads are exercised exactly as in Fabric, only with a local path instead of abfss://.
"""
import importlib.util
import os
import shutil
import sys
import tempfile
import threading
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if not os.environ.get("FVX_TEST_INSTALLED"):   # CI wheel job tests the installed wheels instead
    sys.path.insert(0, os.path.join(HERE, "..", "python"))
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

HAVE = all(importlib.util.find_spec(m) for m in ("deltalake", "duckdb", "pyarrow"))


def blobs(n, d, centers=60, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((centers, d)).astype("float32")
    return (c[rng.integers(0, centers, n)] + 0.3 * rng.standard_normal((n, d))).astype("float32")


@unittest.skipUnless(HAVE, "deltalake / duckdb / pyarrow not installed")
class TestDeltaRsLocal(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="fvx_delta_")
        self.writer_lock = threading.Lock()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _source(self, ids, x, mode="append", cdf=True):
        from fvx_perf.tableio import batch_to_arrow
        from deltalake import write_deltalake
        t = batch_to_arrow({"id": ids.astype(np.int64), "embedding": x},
                           {"id": "int64", "embedding": "vector"})
        write_deltalake(os.path.join(self.dir, "docs"), t, mode=mode,
                        configuration={"delta.enableChangeDataFeed": "true"} if cdf and mode == "overwrite" else None)

    def _mgr(self, codec="bfloat16"):
        from fabric_vecindex import IndexConfig, ReindexPolicy
        from fabric_vecindex.manager import VectorIndexManager
        from fvx_perf import DeltaRsIO, FastLakehouseStore, PerfConfig
        st = FastLakehouseStore(self.dir, "docs", io=DeltaRsIO(), perf=PerfConfig(vector_codec=codec, batch_rows=1500),
                                writer_coordinator=lambda _: self.writer_lock)
        cfg = IndexConfig(metric="cosine", nlist=32, min_rows_for_index=100, backend="builtin_emeans",
                          validation_queries=40)
        return st, VectorIndexManager(st, cfg, ReindexPolicy(min_hours_between_reindex=0), verbose=False)

    def test_round_trip_conversions(self):
        import pyarrow as pa
        from fvx_perf.tableio import arrow_to_batch, batch_to_arrow
        x = blobs(10, 7)
        codes = np.arange(30, dtype=np.uint8).reshape(10, 3)
        t = batch_to_arrow({"id": np.arange(10).astype(str), "v": x, "c": codes},
                           {"id": "string", "v": "vector", "c": "binary"})
        self.assertEqual(t.schema.field("v").type, pa.list_(pa.float32()))
        b = arrow_to_batch(t.slice(2, 5), ["v"], ["c"])        # sliced arrays exercise buffer offsets
        np.testing.assert_array_equal(b["v"], x[2:7])
        np.testing.assert_array_equal(b["c"], codes[2:7])

    def test_build_partial_index_and_search(self):
        x = blobs(4000, 32)
        self._source(np.arange(4000), x, mode="overwrite")
        for codec in ("bfloat16", "int8"):
            st, mgr = self._mgr(codec)
            rep = st.preflight()
            self.assertTrue(rep["ok"], rep)
            self.assertTrue(rep["cdf_enabled"])
            mgr.full_index()
            self.assertEqual(st.search(x[42], 3)["id"].iloc[0], "42")
            # index table: written sorted by cluster_id, no deletion vectors
            from deltalake import DeltaTable
            dt = DeltaTable(st.index_table(st.read_state().index_version))
            lab = dt.to_pyarrow_dataset().to_table(columns=["cluster_id"]).column("cluster_id").to_numpy()
            self.assertTrue((np.diff(lab) >= 0).all())
            self.assertNotEqual(dt.metadata().configuration.get("delta.enableDeletionVectors"), "true")
        new = blobs(100, 32, seed=5)
        self._source(np.arange(5000, 5100), new)
        self.assertEqual(st.search(new[0], 1)["source"].iloc[0], "unindexed")
        self.assertEqual(mgr.incremental_index(), 100)
        self.assertEqual(st.search(new[0], 1)["source"].iloc[0], "index")
        mem = st.load_in_memory()
        _, ids = mem.search(x[7], 3)
        self.assertEqual(ids[0][0], "7")


if __name__ == "__main__":
    unittest.main(verbosity=2)
