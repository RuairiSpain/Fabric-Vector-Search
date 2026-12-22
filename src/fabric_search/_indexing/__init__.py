"""Vector indexes over Eventhouse and Lakehouse tables. Public names are in fabric_search.indexing.

    config, state   settings and the metadata of an index version
    vectors         validation and L2 normalisation
    trainer         e-means training (FAISS or NumPy)
    ivf, health     search in memory, recall, tuning; health metrics and the retraining decision
    stores          the tables in an Eventhouse, or in a Lakehouse with Spark or delta-rs
    manager         VectorIndexManager
"""
from .config import IndexConfig, ReindexPolicy
from .vectors import l2_normalize, prepare_vectors
from .trainer import train_centroids, assign, TrainResult
from .ivf import IVFSearcher, exact_search, recall_at_k, autotune_nprobe
from .health import compute_health, decide_reindex, HealthReport, ReindexDecision
from .state import IndexState

__all__ = [
    "IndexConfig", "ReindexPolicy", "l2_normalize", "prepare_vectors",
    "train_centroids", "assign", "TrainResult", "IVFSearcher", "exact_search",
    "recall_at_k", "autotune_nprobe", "compute_health", "decide_reindex",
    "HealthReport", "ReindexDecision", "IndexState",
]
