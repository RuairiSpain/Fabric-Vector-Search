"""Trains and maintains approximate vector indexes over tables in an Eventhouse or a Lakehouse.

    from fabric_search.indexing import EventhouseStore, IndexConfig, ReindexPolicy, VectorIndexManager

    store = EventhouseStore(spark, cluster_uri, "VectorsDB", "docs", "id", "vector")
    store.setup()
    manager = VectorIndexManager(store, IndexConfig(), ReindexPolicy())
    manager.full_index()        # train
    manager.maintain()          # on a schedule: add new rows, retrain when the thresholds say so

For the index of a SearchIndexClient, get_vector_index_manager() returns the manager.
filtered_recall() and relevance_report() measure the quality of a SearchClient on your own queries.
Needs NumPy; the Eventhouse and Spark stores run in a Fabric notebook."""
from importlib import import_module as _import

_WHERE = {
    "IndexConfig": "config", "ReindexPolicy": "config", "IndexState": "state", "HealthReport": "health",
    "ReindexDecision": "health", "VectorIndexManager": "manager", "EventhouseStore": "stores.eventhouse",
    "SparkLakehouseStore": "stores.spark_lakehouse", "DeltaLakehouseStore": "stores.delta_lakehouse",
    "DeltaStoreConfig": "stores.delta_config", "tables_uri": "stores.onelake", "IndexBusyError": "stores.base",
    "backend_info": "_native._backend", "codec_benchmark": "_native.bench", "kernel_benchmark": "_native.bench",
    "validation": "validation", "exact_search": "ivf", "recall_at_k": "ivf", "autotune_nprobe": "ivf",
    "filtered_recall": "_query.evaluation", "relevance_report": "_query.evaluation",
    "ranking_metrics": "_query.evaluation",
    "SparkEngine": "_engines.spark", "KeywordIndex": "_engines.keyword_index",
}


def __getattr__(name):
    if name not in _WHERE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    where = _WHERE[name]
    package = "fabric_search." if where.startswith(("_engines", "_query", "_native")) else "fabric_search._indexing."
    module = _import(package + where)
    return module if name == "validation" else getattr(module, name)


def __dir__():
    return sorted(_WHERE)


__all__ = sorted(_WHERE)
