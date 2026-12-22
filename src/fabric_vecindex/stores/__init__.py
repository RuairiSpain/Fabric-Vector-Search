"""Store adapters. Each adapter keeps the user's source table untouched and writes
sidecar objects next to it (index tables per version, centroid tables, state, log)."""
from .base import ChangeFeedUnavailable, IndexBusyError, StaleStateError, VectorStore

__all__ = ["VectorStore", "ChangeFeedUnavailable", "IndexBusyError", "StaleStateError"]
