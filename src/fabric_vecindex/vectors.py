"""Vector validation and normalisation."""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np


class VectorValidationError(ValueError):
    pass


def to_matrix(vectors, dim: Optional[int] = None) -> np.ndarray:
    """Convert a list of lists / array-likes / 2-D array to a contiguous float32 matrix."""
    if isinstance(vectors, np.ndarray) and vectors.ndim == 2:
        x = vectors
    else:
        vectors = list(vectors)
        if not vectors:
            return np.zeros((0, dim or 0), dtype="float32")
        x = np.asarray([np.asarray(v, dtype="float32") for v in vectors])
        if x.ndim != 2:
            raise VectorValidationError("vectors have inconsistent dimensions")
    x = np.ascontiguousarray(x, dtype="float32")
    if dim is not None and x.shape[1] != dim:
        raise VectorValidationError(f"expected dimension {dim}, got {x.shape[1]}")
    return x


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale every row to length 1. For cosine similarity: dot(unit a, unit b) == cos(a, b)."""
    x = np.asarray(x)
    if not x.shape[-1]:
        return np.ascontiguousarray(x, dtype="float32")
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    scaled = x / np.where(scale == 0, 1, scale)
    norms = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return np.ascontiguousarray(scaled / np.where(norms == 0, 1, norms), dtype="float32")


def prepare_vectors(vectors, metric: str = "cosine", dim: Optional[int] = None,
                    drop_invalid: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and (for cosine) normalise.

    Returns (matrix, keep_mask). Rows with NaN/inf values or zero length (cosine
    is undefined for a zero vector) are dropped when drop_invalid=True, else an
    error is raised. keep_mask lets the caller drop the matching ids.
    """
    x = to_matrix(vectors, dim)
    finite = np.isfinite(x).all(axis=1)
    nonzero = np.any(x != 0, axis=1)
    keep = finite & (nonzero if metric == "cosine" else True)
    if not keep.all():
        if not drop_invalid:
            raise VectorValidationError(f"{int((~keep).sum())} invalid vectors (NaN/inf/zero-length)")
        x = x[keep]
    if metric == "cosine":
        x = l2_normalize(x)
    return x, keep


def norm_report(x: np.ndarray) -> dict:
    """Used by validation: after cosine preparation every norm should be ~1."""
    n = np.linalg.norm(x, axis=1)
    return {"min_norm": float(n.min()) if len(n) else None,
            "max_norm": float(n.max()) if len(n) else None,
            "mean_norm": float(n.mean()) if len(n) else None}
