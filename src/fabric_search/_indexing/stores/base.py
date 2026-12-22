"""Interface every store implements. The manager only talks to this."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import numpy as np

from ..state import IndexState


class ChangeFeedUnavailable(RuntimeError):
    """The changes since the watermark can no longer be read (e.g. Delta versions vacuumed).
    The manager answers with a full re-index."""


class StaleStateError(RuntimeError):
    """The index state changed under this job (another job activated a newer version)."""


class IndexBusyError(RuntimeError):
    """Another maintenance job holds the index lease."""


class VectorStore(ABC):
    metric: str = "cosine"
    tracks_published_versions = False

    # ---- coordination (optional; the defaults suit single-process stores)
    def acquire_lock(self, owner: str, op: str, ttl_minutes: int) -> bool:
        """Take the index lease. Only one build / partial index / maintenance job may hold it."""
        return True

    def renew_lock(self, owner: str, op: str, ttl_minutes: int) -> bool:
        """Extend a lease owner still holds; False if it was lost. Stores whose lease does not
        expire keep this default. Called from a background thread."""
        return True

    def release_lock(self, owner: str) -> None:
        return None

    def holds_lock(self, owner: str) -> bool:
        """Check a previously acquired lease; distributed stores override this."""
        return True

    def recover_publication(self, owner: str) -> None:
        """Resume an interrupted cutover, where supported."""

    def publish_activation(self, state: IndexState, previous: Optional[IndexState], owner: str) -> None:
        self.activate(state, previous)

    def publish_watermark(self, state: IndexState, expected: IndexState, owner: str) -> None:
        self.set_watermark(state)

    def list_versions(self) -> Optional[List[int]]:
        """Versions whose tables exist, or None if the store cannot tell."""
        return None

    def published_versions(self) -> Optional[List[int]]:
        """Versions that were active at some point and whose tables still exist, or None if unknown.
        keep_versions counts these, so a failed build never displaces a version that served queries."""
        return None

    def generation_floor(self) -> int:
        """Highest reserved number no longer discoverable from physical tables alone."""
        return 0

    def drift_since(self, state: IndexState) -> Optional[str]:
        """Point in time after which source rows count as 'recent' for drift checks."""
        return state.built_at

    def collapse_duplicates(self, version: int) -> int:
        """Collapse duplicate index rows per id to the newest. Returns ids compacted (0 if not needed)."""
        return 0

    def reconcile_deletes(self, version: int, purge: bool = False) -> int:
        """Remove index rows whose source row is gone. Returns rows removed (0 if not needed)."""
        return 0

    # ---- discovery
    @abstractmethod
    def count_source_rows(self) -> int: ...

    @abstractmethod
    def capture_watermark(self) -> str:
        """Freeze 'now' for a build: rows up to this point go into the new version."""

    @abstractmethod
    def sample_source(self, n: int, until: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Random sample of (ids, raw vectors) from the source table."""

    # ---- build
    @abstractmethod
    def create_version(self, version: int) -> None: ...

    @abstractmethod
    def write_centroids(self, version: int, centroids: np.ndarray) -> None: ...

    @abstractmethod
    def assign_and_write(self, version: int, centroids: np.ndarray, after: Optional[str],
                         until: Optional[str]) -> int:
        """Normalise (cosine), assign and append source rows in (after, until] to the index. Returns rows written."""

    @abstractmethod
    def finalize_layout(self, version: int) -> None:
        """Make cluster_id filters cheap (Lakehouse: OPTIMIZE ZORDER; Eventhouse: no-op)."""

    @abstractmethod
    def activate(self, state: IndexState, previous: Optional[IndexState]) -> None:
        """Point search at this version. Atomicity depends on the store."""

    @abstractmethod
    def set_watermark(self, state: IndexState) -> None:
        """Persist a new watermark / nprobe for the active version."""

    @abstractmethod
    def drop_version(self, version: int) -> None: ...

    def drop_retained_version(self, version: int, expected: IndexState, owner: str) -> None:
        self.drop_version(version)

    # ---- state
    @abstractmethod
    def read_state(self) -> Optional[IndexState]: ...

    @abstractmethod
    def write_state(self, state: IndexState) -> None: ...

    @abstractmethod
    def log(self, action: str, version: int, details: dict) -> None: ...

    # ---- health inputs
    @abstractmethod
    def load_centroids(self, version: int) -> np.ndarray: ...

    @abstractmethod
    def list_sizes(self, version: int, nlist: int) -> np.ndarray: ...

    @abstractmethod
    def sample_index(self, version: int, n: int, since: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """(prepared vectors, cluster labels) sampled from the index table."""

    @abstractmethod
    def sample_recent_source(self, since: str, n: int) -> np.ndarray:
        """Raw vectors of source rows added after `since` (drift signal)."""

    # ---- search
    @abstractmethod
    def search(self, query: np.ndarray, k: int, nprobe: int):
        """Return a pandas DataFrame with columns id, score, source."""

    @abstractmethod
    def search_exact(self, query: np.ndarray, k: int):
        """Brute-force ground truth: pandas DataFrame id, score."""
