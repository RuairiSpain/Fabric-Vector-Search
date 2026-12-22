"""Centroid training: FAISS e-means when available, a built-in NumPy e-means otherwise.

Backends
--------
faiss_emeans   faiss.contrib.e_means.NumpyEmeans (FAISS >= 1.16). Preferred.
               Uses spherical=True for cosine so centroids stay on the unit sphere.
               With IndexConfig.balanced, NumpyEmeansBalanced (Euclidean only; centroids
               are re-projected to the sphere afterwards for cosine).
builtin_emeans Pure NumPy implementation of the published e-means update (EMA of
               per-cluster sums and counts, scaling-law batch size and step, cosine
               step decay to 0.1x, dead-cluster revival by splitting, exact closing
               mean). Used when FAISS e-means is not installed. Slower than FAISS but
               dependency-free, so the accelerator works on any Fabric runtime.
faiss_kmeans   Classic Lloyd k-means (faiss.Kmeans). Baseline for validation only.
numpy_lloyd    Classic Lloyd k-means in NumPy (25 iterations). Baseline when FAISS is absent.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .vectors import l2_normalize


@dataclass
class TrainResult:
    centroids: np.ndarray
    labels: np.ndarray
    backend: str
    seconds: float
    train_rows: int
    mse: float                      # mean squared distance to nearest centroid (on unit vectors for cosine)
    recipe: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- assignment

def _cluster_sums(labels: np.ndarray, x: np.ndarray, k: int) -> np.ndarray:
    """Per-cluster sums of rows of x (float64). Sort + reduceat, much faster than unbuffered scatter-add."""
    out = np.zeros((k, x.shape[1]), dtype="float64")
    if len(labels) == 0:
        return out
    order = np.argsort(labels, kind="stable")
    sl = labels[order]
    starts = np.flatnonzero(np.r_[True, sl[1:] != sl[:-1]])
    out[sl[starts]] = np.add.reduceat(x[order].astype("float64", copy=False), starts, axis=0)
    return out

def assign(x: np.ndarray, centroids: np.ndarray, metric: str = "cosine",
           chunk: int = 65536, topn: int = 1):
    """Nearest-centroid assignment.

    Returns (scores, labels). For cosine (unit vectors) scores are similarities,
    higher is closer. For euclidean scores are squared distances, lower is closer.
    With topn > 1 returns the topn nearest lists per row (used for nprobe search).
    """
    x = np.asarray(x, dtype="float32")
    c = np.asarray(centroids, dtype="float32")
    n = len(x)
    out_s = np.empty((n, topn), dtype="float32")
    out_l = np.empty((n, topn), dtype="int64")
    c_sq = (c * c).sum(1)
    for i in range(0, n, chunk):
        xb = x[i:i + chunk]
        ip = xb @ c.T
        if metric == "cosine":
            score = ip                      # higher is better
            order_key = -score
        else:
            score = (xb * xb).sum(1, keepdims=True) + c_sq[None, :] - 2 * ip
            np.maximum(score, 0, out=score)
            order_key = score
        if topn == 1:
            idx = np.argmin(order_key, axis=1)[:, None]
        else:
            kk = min(topn, c.shape[0])
            part = np.argpartition(order_key, kk - 1, axis=1)[:, :kk]
            sub = np.take_along_axis(order_key, part, axis=1)
            idx = np.take_along_axis(part, np.argsort(sub, axis=1), axis=1)
        out_l[i:i + chunk, :idx.shape[1]] = idx
        out_s[i:i + chunk, :idx.shape[1]] = np.take_along_axis(score, idx, axis=1)
    if topn == 1:
        return out_s[:, 0], out_l[:, 0]
    return out_s, out_l


def quantization_mse(x: np.ndarray, centroids: np.ndarray, metric: str = "cosine") -> float:
    """Mean squared distance of rows to their nearest centroid.

    For cosine on unit vectors, squared distance = 2 - 2 * cos, so this is the
    same quantity e-means spherical mode reports, and it is comparable over time.
    """
    if len(x) == 0:
        return 0.0
    s, _ = assign(x, centroids, metric)
    d2 = (2.0 - 2.0 * s) if metric == "cosine" else s
    return float(np.mean(np.maximum(d2, 0)))


# --------------------------------------------------------------------------- backends
def _faiss_emeans_available() -> bool:
    try:
        from faiss.contrib.e_means import NumpyEmeans  # noqa: F401
        return True
    except Exception:
        return False


def _faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except Exception:
        return False


def resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if _faiss_emeans_available():
        return "faiss_emeans"
    return "builtin_emeans"


def _train_faiss_emeans(x, k, metric, nepochs, seed, balanced, max_ppc):
    from faiss.contrib import e_means as fe
    d = x.shape[1]
    kwargs = dict(nepochs=nepochs, seed=seed)
    if balanced:
        em = fe.NumpyEmeansBalanced(d, k, **kwargs)          # Euclidean only
        centroids, labels = em.train(x)
        if metric == "cosine":
            centroids = l2_normalize(np.asarray(centroids))
    else:
        if metric == "cosine":
            kwargs["spherical"] = True
        if max_ppc:
            kwargs["max_points_per_centroid"] = max_ppc
        em = fe.NumpyEmeans(d, k, **kwargs)
        centroids, labels = em.train(x)
    recipe = dict(getattr(em, "recipe", {}) or {})
    recipe = {kk: (vv if isinstance(vv, (int, float, str, bool)) else str(vv)) for kk, vv in recipe.items()}
    return np.asarray(centroids, dtype="float32"), np.asarray(labels), recipe


def _train_faiss_kmeans(x, k, metric, niter, seed, init=None):
    import faiss
    km = faiss.Kmeans(x.shape[1], k, niter=niter, seed=seed, spherical=(metric == "cosine"), verbose=False)
    if init is not None:
        km.train(x, init_centroids=np.ascontiguousarray(init, dtype="float32"))
    else:
        km.train(x)
    _, labels = km.index.search(x, 1)
    return np.asarray(km.centroids, dtype="float32"), labels[:, 0], {"niter": niter}


def _train_numpy_lloyd(x, k, metric, niter, seed):
    """Plain Lloyd k-means in NumPy: validation baseline when FAISS is not installed."""
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    m = "cosine" if metric == "cosine" else "euclidean"
    labels = None
    for _ in range(niter):
        _, labels = assign(x, c, m)
        sums = _cluster_sums(labels, x, k)
        cnt = np.bincount(labels, minlength=k)
        pop = cnt > 0
        c[pop] = (sums[pop] / cnt[pop, None]).astype("float32")
        empty = np.where(~pop)[0]
        if len(empty):                      # re-seed empty clusters from random rows
            c[empty] = x[rng.choice(len(x), len(empty), replace=False)]
        if metric == "cosine":
            c = l2_normalize(c)
    return c.astype("float32"), labels, {"niter": niter, "law": "lloyd"}


def _scaling_recipe(n: int, k: int, d: int, nepochs: float):
    """Batch size and starting step from the e-means scaling laws (FAISS README, eq. 1-3)."""
    coef = 0.00181075 if d <= 16 else 0.014486           # "quality" law at low dimension, else "throughput"
    raw_b = coef * k ** -0.023788 * n ** 1.028066 * nepochs ** 0.900220
    b = 2 ** int(round(math.log2(max(raw_b, 1))))
    b = int(max(1, min(b, max(1, n // 2))))
    alpha0 = 1.1171 * k ** -0.5596 * b ** 0.9644 * n ** -0.4310 * nepochs ** -0.1379
    alpha0 = float(min(1.0, max(1e-4, alpha0)))
    return b, alpha0


def _train_builtin_emeans(x, k, metric, nepochs, seed, unused_threshold=0.1, revive_every=5,
                          init: Optional[np.ndarray] = None, warm_alpha_max: float = 0.5):
    """Reference NumPy e-means (mass-based revival). See module docstring.

    init: optional (k, d) starting centroids (warm start from the previous index).
    """
    rng = np.random.default_rng(seed)
    n, d = x.shape
    spherical = metric == "cosine"
    b, alpha0 = _scaling_recipe(n, k, d, nepochs)
    steps_per_epoch = math.ceil(n / b)
    full_epochs = int(math.floor(nepochs))
    frac = nepochs - full_epochs
    epoch_rows = [n] * full_epochs + ([int(round(frac * n))] if frac > 0 else [])
    total_steps = sum(math.ceil(r / b) for r in epoch_rows)

    if init is not None:
        c = np.ascontiguousarray(init, dtype="float32").copy()
        if spherical:
            c = l2_normalize(c)
        # trust the old centroids: start each with an average-sized mass so that
        # early batches refine them instead of overwriting them
        _, lab0 = assign(x[rng.choice(n, min(n, 64 * k), replace=False)], c, metric)
        cnt0 = np.bincount(lab0, minlength=k).astype("float64")
        mass = np.maximum(cnt0 / max(cnt0.sum(), 1.0) * b, 2.0 ** -16)
        # a step of 1.0 would replace every centroid with the first batch's means and
        # wipe centroids that batch did not touch; cap it so old centroids are refined
        alpha0 = min(alpha0, warm_alpha_max)
    else:
        c = x[rng.choice(n, k, replace=False)].copy()
        mass = np.full(k, 2.0 ** -16, dtype="float64")
    sums = c.astype("float64") * mass[:, None]
    n_splits = 0
    step = 0
    last_labels = np.full(n, -1, dtype="int64")
    for e, rows in enumerate(epoch_rows):
        order = rng.permutation(n)[:rows]
        final_pass = e == len(epoch_rows) - 1
        for i in range(0, rows, b):
            idx = order[i:i + b]
            xb = x[idx]
            _, lab = assign(xb, c, "cosine" if spherical else "euclidean")
            if final_pass:
                last_labels[idx] = lab
            bs = _cluster_sums(lab, xb, k)
            bc = np.bincount(lab, minlength=k).astype("float64")
            cos_t = 0.5 * (1 + math.cos(math.pi * step / max(total_steps, 1)))
            alpha = alpha0 * (0.1 + 0.9 * cos_t)
            sums = (1 - alpha) * sums + alpha * bs
            mass = (1 - alpha) * mass + alpha * bc
            c = (sums / np.maximum(mass, 1e-30)[:, None]).astype("float32")
            if spherical:
                c = l2_normalize(c)
            step += 1
            # mass-based revival: split a busy list into a starved one
            if not final_pass and step % revive_every == 0:
                mean_mass = mass.mean()
                dead = np.where(mass < unused_threshold * mean_mass)[0]
                if len(dead):
                    dead = dead[np.argsort(mass[dead])][:max(1, k // 50)]   # bounded churn per check
                    donors = np.argsort(-mass)
                    for j, donor in zip(dead, donors):
                        if mass[donor] <= 2 * mean_mass:
                            break
                        eps = 1e-4 * rng.standard_normal(d).astype("float32") * (np.abs(c[donor]).mean() + 1e-12)
                        c[j] = c[donor] + eps
                        c[donor] = c[donor] - eps
                        if spherical:
                            c[[j, donor]] = l2_normalize(c[[j, donor]])
                        half = mass[donor] / 2
                        mass[j] = mass[donor] = half
                        sums[j] = c[j].astype("float64") * half
                        sums[donor] = c[donor].astype("float64") * half
                        n_splits += 1
    # closing: exact mean of the points the final pass assigned (paper / FAISS behaviour)
    seen = last_labels >= 0
    if seen.any():
        cs = _cluster_sums(last_labels[seen], x[seen], k)
        cnt = np.bincount(last_labels[seen], minlength=k)
        populated = cnt > 0
        c[populated] = (cs[populated] / cnt[populated, None]).astype("float32")
        if spherical:
            c = l2_normalize(c)
    recipe = {"batch_size": b, "alpha0": alpha0, "steps_per_pass": steps_per_epoch,
              "total_steps": total_steps, "n_splits": n_splits, "law": "builtin"}
    return c.astype("float32"), last_labels, recipe


# --------------------------------------------------------------------------- public
def train_centroids(x: np.ndarray, k: int, metric: str = "cosine", backend: str = "auto",
                    nepochs: float = 5.0, seed: int = 1234, balanced: bool = False,
                    max_points_per_centroid: Optional[int] = 256,
                    init: Optional[np.ndarray] = None) -> TrainResult:
    """Train k centroids on prepared vectors (already unit-length for cosine).

    init: (k, d) starting centroids for a warm start. Supported by builtin_emeans and
    faiss_kmeans; the FAISS e-means API takes no initial centroids, so "auto" switches
    to builtin_emeans for a warm start and an explicit faiss_emeans trains cold.
    """
    x = np.ascontiguousarray(x, dtype="float32")
    if len(x) < k:
        raise ValueError(f"need at least k={k} training rows, got {len(x)}")
    rng = np.random.default_rng(seed)
    if max_points_per_centroid and len(x) > max_points_per_centroid * k:
        x = x[rng.choice(len(x), max_points_per_centroid * k, replace=False)]
    if init is not None and backend == "auto":
        be = "builtin_emeans"
    else:
        be = resolve_backend(backend)
    if init is not None and be not in ("builtin_emeans", "faiss_kmeans"):
        init = None                          # backend cannot warm start: train cold
    t0 = time.time()
    if be == "faiss_emeans":
        c, labels, recipe = _train_faiss_emeans(x, k, metric, nepochs, seed, balanced, None)
    elif be == "faiss_kmeans":
        c, labels, recipe = _train_faiss_kmeans(x, k, metric, niter=25 if init is None else 10, seed=seed, init=init)
    elif be == "numpy_lloyd":
        c, labels, recipe = _train_numpy_lloyd(x, k, metric, niter=25, seed=seed)
    elif be == "builtin_emeans":
        c, labels, recipe = _train_builtin_emeans(x, k, metric, nepochs, seed, init=init)
    else:
        raise ValueError(f"unknown backend {be!r}")
    secs = time.time() - t0
    recipe = dict(recipe or {})
    recipe["warm_start"] = init is not None
    return TrainResult(centroids=c, labels=np.asarray(labels), backend=be, seconds=secs,
                       train_rows=len(x), mse=quantization_mse(x, c, metric), recipe=recipe)
