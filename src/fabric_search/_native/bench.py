"""Benchmarks used by the validation notebook and benchmarks/run_benchmarks.py.

kernel_benchmark  NumPy reference vs Rust for each kernel (seconds, speed-up, max difference)
codec_benchmark   recall@k and bytes/vector for each codec (+ truncation), exact scan, so the
                  numbers isolate compression loss from IVF loss
"""
from __future__ import annotations

import math
import time
from typing import Iterable, Optional, Sequence

import numpy as np

from . import _reference as ref
from . import kernels as K
from ._backend import NATIVE
from .._indexing.codecs import Codec, rescore_codec


def _time(fn, repeats=3):
    best, out = float("inf"), None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def kernel_benchmark(n: int = 100_000, d: int = 384, nlist: int = 512, repeats: int = 3, seed: int = 0):
    """Times each kernel in NumPy and Rust, and reports the largest difference of the results."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    x = ref.l2_normalize(rng.standard_normal((n, d)).astype(np.float32))
    c = ref.l2_normalize(rng.standard_normal((nlist, d)).astype(np.float32))
    labels = rng.integers(0, nlist, n).astype(np.int64)
    q = x[0]
    cal = Codec.calibrate("int8", x[:20_000])
    i8 = cal.encode(x).view(np.int8)
    bf = ref.encode_bf16(x)
    cases = [
        ("l2_normalize", lambda: ref.l2_normalize(x), lambda: K.l2_normalize(x)),
        ("assign (fused)", lambda: ref.assign_lists(x, c)[1], lambda: K.assign(x, c)[1][:, None]),
        ("cluster_sums", lambda: ref.cluster_sums(labels, x, nlist)[0], lambda: K.cluster_sums(labels, x, nlist)),
        ("encode bfloat16", lambda: ref.encode_bf16(x), lambda: K.encode_bf16(x)),
        ("encode int8", lambda: ref.encode_int8(x, cal.params["mid"], cal.params["scale"]),
         lambda: K.encode_int8(x, cal.params["mid"], cal.params["scale"])),
        ("scan bfloat16", lambda: ref.score_half(q, bf, "bfloat16"), lambda: K.score_half(q, bf, "bfloat16")),
        ("scan int8", lambda: ref.score_int8(q, i8, cal.params["mid"], cal.params["scale"]),
         lambda: K.score_int8(q, i8, cal.params["mid"], cal.params["scale"])),
    ]
    rows = []
    for name, f_ref, f_fast in cases:
        t_ref, o_ref = _time(f_ref, repeats)
        if NATIVE is None:
            rows.append({"kernel": name, "numpy_s": round(t_ref, 4), "rust_s": None, "speedup": None, "max_diff": None})
            continue
        t_fast, o_fast = _time(f_fast, repeats)
        a, b = np.asarray(o_ref), np.asarray(o_fast).reshape(np.asarray(o_ref).shape)
        diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
        if name.startswith("assign"):
            diff = float(np.mean(a != b))          # share of rows assigned differently (float ties)
        rows.append({"kernel": name, "numpy_s": round(t_ref, 4), "rust_s": round(t_fast, 4),
                     "speedup": round(t_ref / max(t_fast, 1e-9), 2), "max_diff": diff})
    return pd.DataFrame(rows)


def codec_benchmark(x: np.ndarray, n_queries: int = 200, k: int = 10,
                    codecs: Sequence[str] = ("float32", "bfloat16", "float16", "int8", "binary"),
                    truncations: Iterable[Optional[int]] = (None,), oversampling: Optional[dict] = None,
                    keep_original: str = "bfloat16", seed: int = 0):
    """Recall@k of a full scan with each codec vs float32 exact search on the original vectors."""
    import pandas as pd
    from .._indexing.stores.delta_config import DEFAULT_OVERSAMPLING
    os_ = dict(DEFAULT_OVERSAMPLING, **(oversampling or {}))
    from .._indexing.vectors import prepare_vectors
    x, _ = prepare_vectors(x)
    if len(x) < 2 or n_queries < 1 or k < 1:
        raise ValueError("benchmark requires at least two valid vectors and positive n_queries and k")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    nq = min(n_queries, max(1, len(x) // 5))
    Q, x = x[order[:nq]], x[order[nq:]]
    k = min(k, len(x))
    truth = np.argsort(-(Q @ x.T), axis=1)[:, :k]
    rows = []
    for t in truncations:
        xt = ref.truncate(x, t) if t else x
        Qt = ref.truncate(Q, t) if t else Q
        for name in codecs:
            for resc in ((False, True) if name in ("int8", "binary") else (False,)):
                codec = Codec.calibrate(name, xt[:50_000])
                codes = codec.encode(xt)
                rc = rescore_codec(keep_original, xt.shape[1]) if resc else None
                rcodes = rc.encode(xt) if rc else None
                hits = 0
                t0 = time.perf_counter()
                for i, q in enumerate(Qt):
                    s = codec.score(codec.prepare_query(q), codes)
                    m = min(len(x), max(k, int(math.ceil(k * (os_[name] if resc else 1)))))
                    cand = np.argpartition(-s, m - 1)[:m]
                    sc = s[cand] if rc is None else rc.decode(rcodes[cand]) @ q
                    top = cand[np.argsort(-sc)[:k]]
                    hits += len(set(top.tolist()) & set(truth[i].tolist()))
                dt = (time.perf_counter() - t0) / len(Qt)
                rows.append({"codec": name, "truncate": t or x.shape[1], "rescore": resc,
                             "oversampling": os_[name] if resc else 1, f"recall@{k}": round(hits / (k * len(Qt)), 4),
                             "bytes_per_vector": codec.bytes_per_vector + (rc.bytes_per_vector if rc else 0),
                             "scan_bytes_per_vector": codec.bytes_per_vector,
                             "ms_per_query_full_scan": round(dt * 1000, 2)})
    return pd.DataFrame(rows)
