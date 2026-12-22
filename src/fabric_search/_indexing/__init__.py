"""fabric_search._indexing: drop-in e-means IVF vector index for Microsoft Fabric Eventhouse and Lakehouse.

Core pieces (pure NumPy, testable anywhere):
    config      - IndexConfig and ReindexPolicy (admin thresholds)
    vectors     - validation and L2 normalisation (cosine -> unit vectors)
    trainer     - e-means training (FAISS e-means, built-in fallback, or Lloyd baseline)
    ivf         - in-memory IVF searcher, recall measurement, nprobe auto-tuning
    health      - index health metrics and the auto-reindex decision
    state       - index version metadata

Fabric pieces (need a Fabric notebook):
    stores.eventhouse  - sidecar tables + KQL search functions in an Eventhouse (KQL database)
    stores.lakehouse   - sidecar Delta tables + Spark search in a Lakehouse
    manager            - VectorIndexManager: full_index / incremental_index / maintain / search
"""
from .config import IndexConfig, ReindexPolicy
from .vectors import l2_normalize, prepare_vectors
from .trainer import train_centroids, assign, TrainResult
from .ivf import IVFSearcher, exact_search, recall_at_k, autotune_nprobe
from .health import compute_health, decide_reindex, HealthReport, ReindexDecision
from .state import IndexState

__version__ = "0.2.1"
__all__ = [
    "IndexConfig", "ReindexPolicy", "l2_normalize", "prepare_vectors",
    "train_centroids", "assign", "TrainResult", "IVFSearcher", "exact_search",
    "recall_at_k", "autotune_nprobe", "compute_health", "decide_reindex",
    "HealthReport", "ReindexDecision", "IndexState",
]
