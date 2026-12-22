"""NumPy implementations of vector kernels used by indexing and Lakehouse search."""
from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        x = np.ascontiguousarray(x, dtype=np.float32)
        n = np.float32(np.sqrt(np.sum(x * x, dtype=np.float32)))
        return np.ascontiguousarray(x / np.maximum(n, np.float32(eps)), dtype=np.float32)
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = np.sqrt((x * x).sum(axis=1, keepdims=True, dtype=np.float32))
    return np.ascontiguousarray(x / np.maximum(n, np.float32(eps)), dtype=np.float32)


def truncate(x: np.ndarray, dim: int, renormalize: bool = True, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if not 1 <= dim <= x.shape[1]:
        raise ValueError(f"truncate dimension {dim} must be in 1..={x.shape[1]}")
    out = np.ascontiguousarray(x[:, :dim])
    return l2_normalize(out, eps) if renormalize else out


def assign_lists(x: np.ndarray, centroids: np.ndarray, metric: str = "cosine", topn: int = 1,
                 chunk: int = 16384):
    x = np.ascontiguousarray(x, dtype=np.float32)
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    n, k = len(x), len(c)
    keep = min(topn, k)
    scores = np.full((n, topn), np.nan, dtype=np.float32)
    labels = np.full((n, topn), -1, dtype=np.int64)
    c_sq = (c * c).sum(1)
    for i in range(0, n, chunk):
        xb = x[i:i + chunk]
        s = xb @ c.T
        if metric == "cosine":
            key = -s
        else:
            s = np.maximum((xb * xb).sum(1, keepdims=True) + c_sq[None, :] - 2 * s, 0)
            key = s
        idx = np.argmin(key, axis=1)[:, None] if keep == 1 else np.argsort(key, axis=1, kind="stable")[:, :keep]
        labels[i:i + chunk, :keep] = idx
        scores[i:i + chunk, :keep] = np.take_along_axis(s, idx, axis=1)
    return scores, labels


def assign(x: np.ndarray, centroids: np.ndarray, metric: str = "cosine", topn: int = 1):
    scores, labels = assign_lists(x, centroids, metric, topn)
    if topn == 1:
        return scores[:, 0], labels[:, 0]
    return scores, labels


def cluster_sums_and_counts(labels: np.ndarray, x: np.ndarray, k: int):
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) and (labels.min() < 0 or labels.max() >= k):
        raise ValueError(f"labels outside 0..{k}")
    out = np.zeros((k, x.shape[1]), dtype=np.float64)
    counts = np.bincount(labels, minlength=k).astype(np.int64)
    if len(labels):
        order = np.argsort(labels, kind="stable")
        sl = labels[order]
        starts = np.flatnonzero(np.r_[True, sl[1:] != sl[:-1]])
        out[sl[starts]] = np.add.reduceat(np.asarray(x, dtype=np.float64)[order], starts, axis=0)
    return out, counts


def cluster_sums(labels: np.ndarray, x: np.ndarray, k: int) -> np.ndarray:
    return cluster_sums_and_counts(labels, x, k)[0]


def encode_bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    nan = np.isnan(np.ascontiguousarray(x, dtype=np.float32))
    rounded = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    if nan.any():
        rounded[nan] = ((u[nan] >> 16) | 0x0040).astype(np.uint16)
    return rounded


def decode_bf16(c: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(c, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def encode_f16(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def decode_f16(c: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(c, dtype=np.uint16).view(np.float16).astype(np.float32)


def encode_int8(x: np.ndarray, mid: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mid = np.asarray(mid, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    safe = np.where(scale > 0, scale, np.float32(1))
    q = np.where(scale > 0, np.rint((x - mid) / safe), np.float32(0))
    return np.clip(q, -127, 127).astype(np.int8)


def decode_int8(c: np.ndarray, mid: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (np.asarray(mid, np.float32) + np.asarray(scale, np.float32) * np.asarray(c, np.float32)).astype(np.float32)


def encode_binary(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    bits = np.asarray(x, dtype=np.float32) > np.asarray(mean, dtype=np.float32)
    return np.packbits(bits, axis=1, bitorder="big")


def _rows(n, starts, ends):
    if starts is None:
        return np.arange(n)
    if ends is None:
        if not isinstance(starts, (list, tuple)):
            raise ValueError("ranges must be a sequence of (start, end) pairs")
        ranges = starts
    else:
        ranges = list(zip(starts, ends))
    parts = [np.arange(s, e) for s, e in ranges]
    for s, e in ranges:
        if s < 0 or s > e or e > n:
            raise ValueError(f"range ({s}, {e}) is outside 0..{n}")
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def score_f32(q, x, starts=None, ends=None):
    r = _rows(len(x), starts, ends)
    return (np.asarray(x, np.float32)[r] @ np.asarray(q, np.float32)).astype(np.float32)


def score_half(q, codes, kind, starts=None, ends=None):
    r = _rows(len(codes), starts, ends)
    dec = decode_bf16(codes[r]) if kind == "bfloat16" else decode_f16(codes[r])
    return (dec @ np.asarray(q, np.float32)).astype(np.float32)


def score_int8(q, codes, mid, scale, starts=None, ends=None):
    r = _rows(len(codes), starts, ends)
    q = np.asarray(q, np.float32)
    qm = float(q @ np.asarray(mid, np.float32))
    qs = q * np.asarray(scale, np.float32)
    return (qm + codes[r].astype(np.float32) @ qs).astype(np.float32)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def score_binary(qbits, codes, dim, starts=None, ends=None):
    r = _rows(len(codes), starts, ends)
    ham = _POP[np.bitwise_xor(codes[r], np.asarray(qbits, np.uint8)[None, :])].sum(axis=1, dtype=np.int64)
    return (dim - 2.0 * ham).astype(np.float32)
