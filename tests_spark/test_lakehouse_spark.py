"""SparkLakehouseStore on a real local Spark session with Delta tables.

    pip install "pyspark==4.0.1" "delta-spark==4.0.0" numpy "pandas<3" pyarrow pytest      # needs Java 17 or 21
    python -m pytest tests_spark

Delta jars are downloaded from Maven Central, or read from FVI_DELTA_JARS (a folder) when it is set.
"""
import glob
import os
import sys
import time
import warnings

import numpy as np
import pytest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (SRC, os.environ.get("PYTHONPATH")) if p)   # for the workers
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

from fabric_search._indexing import IndexConfig  # noqa: E402
from fabric_search._indexing.manager import VectorIndexManager  # noqa: E402
from fabric_search._indexing.stores.spark_lakehouse import SparkLakehouseStore  # noqa: E402

DIM = 16
CENTRES = np.random.default_rng(0).standard_normal((20, DIM))


@pytest.fixture(scope="session")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession
    home = tmp_path_factory.mktemp("spark")
    b = (SparkSession.builder.master("local[4]").appName("fabric_search._indexing")
         .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
         .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
         .config("spark.sql.shuffle.partitions", "4").config("spark.ui.enabled", "false")
         .config("spark.databricks.delta.snapshotPartitions", "2")
         .config("spark.sql.warehouse.dir", str(home / "warehouse"))
         .config("spark.driver.extraJavaOptions", f"-Dderby.system.home={home}"))
    jars = os.environ.get("FVI_DELTA_JARS")
    b = b.config("spark.jars", ",".join(glob.glob(os.path.join(jars, "*.jar")))) if jars \
        else configure_spark_with_delta_pip(b)
    session = b.getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def vec(i, seed=1):
    return [float(v) for v in CENTRES[i % 20] + .3 * np.random.default_rng([seed, i]).standard_normal(DIM)]


def write(spark, table, rows, mode="append", ts=None):
    from pyspark.sql import functions as F
    df = spark.createDataFrame(rows, "id string, embedding array<float>")
    if ts is not None:
        df = df.withColumn("ts", F.lit(ts).cast("bigint"))
    df.write.format("delta").mode(mode).saveAsTable(table)


def build(spark, table, n=600, change_mode="cdf"):
    ts = 1 if change_mode == "column" else None
    spark.sql(f"CREATE TABLE {table} (id string, embedding array<float>{', ts bigint' if ts else ''}) USING delta "
              "TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    write(spark, table, [(f"d{i}", vec(i)) for i in range(n)], ts=ts)
    store = SparkLakehouseStore(spark, table, change_mode=change_mode, change_column="ts" if ts else None)
    mgr = VectorIndexManager(store, IndexConfig(nlist=8, nprobe=8, backend="builtin_emeans", validation_queries=20),
                             verbose=False)
    mgr.full_index(force=True)
    return mgr


def top(mgr, v, k=1):
    return [tuple(r) for r in mgr.search(np.array(v), k)[["id", "source"]].values]


def index_ids(mgr):
    st = mgr.store
    return {r["id"] for r in st.spark.table(st.index_table(st.read_state().index_version)).select("id").collect()}


def test_overwrite_with_the_same_ids(spark):
    mgr = build(spark, "overwritten")
    new = [(f"d{i}", vec(i, seed=2)) for i in range(400)]                  # d400..d599 disappear
    write(spark, "overwritten", new, mode="overwrite")
    assert top(mgr, new[7][1]) == [("d7", "unindexed")]
    assert mgr.incremental_index() == 400
    assert top(mgr, new[7][1]) == [("d7", "index")]
    assert index_ids(mgr) == {f"d{i}" for i in range(400)}


def test_duplicate_id_in_one_commit_does_not_block_other_rows(spark):
    mgr = build(spark, "duplicated")
    a, b, good = vec(3, 5), vec(4, 5), vec(5, 5)
    write(spark, "duplicated", [("d3", a), ("d3", b), ("new", good), (None, good)])
    with pytest.warns(RuntimeWarning, match="several new rows in one commit.*d3"):
        assert top(mgr, good) == [("new", "unindexed")]
    assert "d3" not in {i for i, _ in top(mgr, vec(3), 600)}
    with pytest.warns(RuntimeWarning, match="d3"):
        assert mgr.incremental_index() == 1
    assert "new" in index_ids(mgr) and "d3" not in index_ids(mgr)
    log = spark.table(mgr.store.log_table).where("action = 'duplicate_ids_skipped'").collect()
    assert len(log) == 1 and "d3" in log[0]["details"]
    spark.sql("DELETE FROM duplicated WHERE id = 'd3'")
    write(spark, "duplicated", [("d3", a)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert mgr.incremental_index() == 1
    assert top(mgr, a) == [("d3", "index")]


def test_malformed_vector_does_not_stop_a_build(spark):
    spark.sql("CREATE TABLE malformed (id string, embedding array<float>) USING delta "
              "TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    write(spark, "malformed", [(f"d{i}", vec(i)) for i in range(600)] + [("short", [1.0]), ("zero", [0.0] * DIM)])
    mgr = VectorIndexManager(SparkLakehouseStore(spark, "malformed"), IndexConfig(nlist=8, backend="builtin_emeans",
                                                                            validation_queries=20), verbose=False)
    mgr.full_index(force=True)
    assert index_ids(mgr) == {f"d{i}" for i in range(600)}


def test_column_mode_does_not_return_deleted_rows(spark):
    mgr = build(spark, "col_mode", change_mode="column")
    q = vec(11)
    before = [i for i, _ in top(mgr, q, 5)]
    spark.sql(f"DELETE FROM col_mode WHERE id IN ('{before[0]}', '{before[1]}')")
    after = [i for i, _ in top(mgr, q, 5)]
    assert len(after) == 5 and not set(before[:2]) & set(after)
    assert after[:3] == before[2:]


def test_lease_is_renewed_while_a_job_runs(spark):
    mgr = build(spark, "leased")
    st = mgr.store
    assert st.acquire_lock("a", "test", 1)
    first = st._lease_rows()[0]["expires_at"]
    time.sleep(1)
    assert st.renew_lock("a", "test", 30) and st._lease_rows()[0]["expires_at"] > first
    assert not st.renew_lock("b", "test", 30)
    st.release_lock("a")
    assert not st.renew_lock("a", "test", 30)
    mgr._heartbeat_seconds = 0.2                           # renewals and the publication write the same Delta row
    write(spark, "leased", [("late", vec(1, 9))])
    assert mgr.incremental_index() == 1
    assert st.read_state().rows_added_since_build == 1


# ------------------------------------------------------------------------------------------ search
def search_client(spark, table, change_mode="cdf"):
    """200 rows; the text of row i holds a word per property, so expected results are easy to compute."""
    from fabric_search._engines.spark import SparkEngine
    from fabric_search._search_client import SearchClient
    from fabric_search.indexes.models import (HnswAlgorithmConfiguration, SearchableField, SearchField, SearchIndex,
                                              SimpleField, VectorSearch, VectorSearchProfile)
    spark.sql(f"CREATE TABLE {table} (id string, body string, n int, tags array<string>, at timestamp, "
              "embedding array<float>) USING delta TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    add_docs(spark, table, range(200))
    store = SparkLakehouseStore(spark, table, change_mode=change_mode, change_column="n" if change_mode == "column" else None)
    mgr = VectorIndexManager(store, IndexConfig(nlist=8, nprobe=8, backend="builtin_emeans", validation_queries=20),
                             verbose=False)
    mgr.full_index(force=True)
    index = SearchIndex(name="docs", fields=[
        SimpleField(name="id", type="Edm.String", key=True, filterable=True),
        SearchableField(name="body", analyzer_name="en.lucene"),
        SimpleField(name="n", type="Edm.Int32", filterable=True, sortable=True),
        SimpleField(name="tags", type="Collection(Edm.String)", filterable=True),
        SimpleField(name="at", type="Edm.DateTimeOffset", filterable=True, sortable=True),
        SearchField(name="embedding", type="Collection(Edm.Single)", searchable=True, vector_search_dimensions=DIM,
                    vector_search_profile_name="p")],
        vector_search=VectorSearch(profiles=[VectorSearchProfile(name="p", algorithm_configuration_name="a")],
                                   algorithms=[HnswAlgorithmConfiguration(name="a")]))
    engine = SparkEngine(store, index)
    engine.keyword.build()
    return SearchClient("https://unused.kusto.fabric.microsoft.com", "docs", None, fabric_engine=engine), engine, mgr


def doc(i):
    import datetime as dt
    body = f"item{i} {'running shoes' if i % 10 == 0 else 'shoes for running' if i % 10 == 1 else 'walking boots'}"
    return (f"d{i}", body, i, ["even" if i % 2 == 0 else "odd"], dt.datetime(2026, 1, 1) + dt.timedelta(hours=i), vec(i))


def add_docs(spark, table, ids):
    spark.createDataFrame([doc(i) for i in ids], spark.table(table).schema).write.format("delta").mode("append").saveAsTable(table)


def test_search_agrees_with_the_local_engine(spark):
    from fabric_search._engines.engine import LocalEngine
    from fabric_search._search_client import SearchClient
    from fabric_search.models import VectorizedQuery
    client, engine, _ = search_client(spark, "searched")
    rows = [dict(zip(("id", "body", "n", "tags", "at", "embedding"), doc(i))) for i in range(200)]
    local = SearchClient("https://unused.kusto.fabric.microsoft.com", "docs", None,
                         fabric_engine=LocalEngine(engine.index, rows, nlist=8, nprobe=8))
    v = [VectorizedQuery(vector=vec(12), k_nearest_neighbors=10, fields="embedding")]
    for text, kw in [("runs", {}), ("walks boot", {"search_mode": "all"}), ('"running shoes"', {"include_total_count": True}),
                     ("shoes -item20", {"search_mode": "all", "include_total_count": True}), ("item7", {"vector_queries": v}),
                     (None, {"vector_queries": v}), (None, {"vector_queries": v, "filter": "tags/any(t: t eq 'odd') and n lt 150"}),
                     (None, {"vector_queries": v, "filter": "n lt 100", "vector_filter_mode": "strictPostFilter"}),
                     ("boots", {"order_by": ["n desc"], "filter": "at lt 2026-01-04T00:00:00Z"}),
                     (None, {"order_by": ["at desc"], "include_total_count": True, "skip": 5})]:
        got, want = (c.search(text, top=12, select=["id", "n"], **kw) for c in (client, local))
        a, b = list(got), list(want)
        assert [d["id"] for d in a] == [d["id"] for d in b] and a, (text, kw)
        assert np.allclose([d["@search.score"] for d in a], [d["@search.score"] for d in b], atol=1e-4), (text, kw)
        assert got.get_count() == want.get_count(), (text, kw)
    assert client.get_document("d3")["n"] == 3 and client.get_document_count() == 200


@pytest.mark.parametrize("mode", ["cdf", "column", "antijoin"])
def test_keyword_index_refresh(spark, mode):
    client, engine, mgr = search_client(spark, f"refreshed_{mode}", mode)
    add_docs(spark, f"refreshed_{mode}", [500])
    spark.sql(f"DELETE FROM refreshed_{mode} WHERE id = 'd3'")
    assert engine.keyword.refresh()["action"] == "refresh"
    assert [d["id"] for d in client.search("item500")] == ["d500"]
    assert not list(client.search("item3"))
    engine.keyword.analysis = "other"                          # as after a change of analyzer
    assert engine.keyword.refresh()["action"] == "build"


def test_load_in_memory(spark):
    mgr = build(spark, "in_memory")
    scores, ids = mgr.store.load_in_memory().search(np.array(vec(5)), 3)
    want = mgr.search(np.array(vec(5)), 3)
    assert ids[0].tolist() == want["id"].tolist() and np.allclose(scores[0], want["score"], atol=1e-5)
