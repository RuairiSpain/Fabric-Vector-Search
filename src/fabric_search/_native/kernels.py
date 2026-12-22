"""Numeric kernels. Each call uses the Rust module when installed, else NumPy.

Inputs are made C-contiguous with the right dtype here, so the Rust side can read them
in place (zero copy). Arrow data from DuckDB / Polars / delta-rs arrives as one flat
float32 buffer, which `fabric_search._indexing.stores.tableio` reshapes without copying.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from . import _reference as ref
from ._backend import NATIVE


def _f32(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def _ranges(ranges: Optional[Sequence]):
    if ranges is None:
        return None, None
    r = np.asarray(ranges, dtype=np.int64).reshape(-1, 2)
    return np.ascontiguousarray(r[:, 0]), np.ascontiguousarray(r[:, 1])


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Unit-normalise rows (1-D input: the single vector)."""
    x = np.asarray(x)
    if x.ndim == 1:
        return l2_normalize(x[None, :], eps)[0]
    if NATIVE is not None:
        return NATIVE.l2_normalize(_f32(x), float(eps))
    return ref.l2_normalize(x, eps)


def truncate(x: np.ndarray, dim: int, renormalize: bool = True) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return truncate(x[None, :], dim, renormalize)[0]
    if NATIVE is not None:
        return NATIVE.truncate(_f32(x), int(dim), bool(renormalize))
    return ref.truncate(x, dim, renormalize)


def assign(x: np.ndarray, centroids: np.ndarray, metric: str = "cosine", *, topn: int = 1):
    """Nearest centroids of each row: (scores, labels), 1-D when topn == 1.

    Cosine (unit vectors) scores are similarities, higher is closer. Euclidean scores are squared
    distances, lower is closer."""
    if NATIVE is not None:
        s, l = NATIVE.assign_lists(_f32(x), _f32(centroids), metric, int(topn))
    else:
        s, l = ref.assign_lists(x, centroids, metric, int(topn))
    if topn == 1:
        return s[:, 0], l[:, 0]
    kk = min(topn, len(centroids))
    return s[:, :kk], l[:, :kk]


def cluster_sums_and_counts(labels: np.ndarray, x: np.ndarray, k: int):
    labels = np.ascontiguousarray(labels, dtype=np.int64)
    if NATIVE is not None:
        return NATIVE.cluster_sums(labels, _f32(x), int(k))
    return ref.cluster_sums(labels, x, k)


def cluster_sums(labels: np.ndarray, x: np.ndarray, k: int) -> np.ndarray:
    """Per-cluster sums of the rows of x (float64, k x d)."""
    return cluster_sums_and_counts(labels, x, k)[0]


# ----------------------------------------------------------------------------- codecs / scoring

def encode_bf16(x):
    return NATIVE.encode_bf16(_f32(x)) if NATIVE is not None else ref.encode_bf16(x)


def decode_bf16(c):
    c = np.ascontiguousarray(c, dtype=np.uint16)
    return NATIVE.decode_bf16(c) if NATIVE is not None else ref.decode_bf16(c)


def encode_f16(x):
    return NATIVE.encode_f16(_f32(x)) if NATIVE is not None else ref.encode_f16(x)


def decode_f16(c):
    c = np.ascontiguousarray(c, dtype=np.uint16)
    return NATIVE.decode_f16(c) if NATIVE is not None else ref.decode_f16(c)


def encode_int8(x, mid, scale):
    if NATIVE is not None:
        return NATIVE.encode_int8(_f32(x), _f32(mid), _f32(scale))
    return ref.encode_int8(x, mid, scale)


def decode_int8(c, mid, scale):
    c = np.ascontiguousarray(c, dtype=np.int8)
    if NATIVE is not None:
        return NATIVE.decode_int8(c, _f32(mid), _f32(scale))
    return ref.decode_int8(c, mid, scale)


def encode_binary(x, mean):
    if NATIVE is not None:
        return NATIVE.encode_binary(_f32(x), _f32(mean))
    return ref.encode_binary(x, mean)


def score_f32(q, x, ranges=None):
    s, e = _ranges(ranges)
    if NATIVE is not None:
        return NATIVE.score_f32(_f32(q), _f32(x), s, e)
    return ref.score_f32(q, x, s, e)


def score_half(q, codes, kind, ranges=None):
    s, e = _ranges(ranges)
    codes = np.ascontiguousarray(codes, dtype=np.uint16)
    if NATIVE is not None:
        return NATIVE.score_half(_f32(q), codes, kind, s, e)
    return ref.score_half(q, codes, kind, s, e)


def score_int8(q, codes, mid, scale, ranges=None):
    s, e = _ranges(ranges)
    codes = np.ascontiguousarray(codes, dtype=np.int8)
    if NATIVE is not None:
        return NATIVE.score_int8(_f32(q), codes, _f32(mid), _f32(scale), s, e)
    return ref.score_int8(q, codes, mid, scale, s, e)


def score_binary(qbits, codes, dim, ranges=None):
    s, e = _ranges(ranges)
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    qbits = np.ascontiguousarray(qbits, dtype=np.uint8)
    if NATIVE is not None:
        return NATIVE.score_binary(qbits, codes, int(dim), s, e)
    return ref.score_binary(qbits, codes, dim, s, e)
