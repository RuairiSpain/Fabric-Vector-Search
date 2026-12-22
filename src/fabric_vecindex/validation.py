"""Validation suite used by notebooks/05_validation.ipynb.

offline_benchmark()  algorithm checks on synthetic or sampled data (no index needed)
live_validation()    checks against a built index in an Eventhouse or Lakehouse
Each returns a list of check dicts: {check, value, threshold, passed, detail}.
"""
from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from .config import IndexConfig, ReindexPolicy
from .health import compute_health, decide_reindex, list_balance
from .ivf import IVFSearcher, autotune_nprobe, exact_search, recall_at_k
from .trainer import assign, quantization_mse, train_centroids
from .vectors import prepare_vectors


def _check(name, value, threshold, passed, detail=""):
    return {"check": name, "value": value, "threshold": threshold, "passed": bool(passed), "detail": detail}


def synthetic_embeddings(n=50_000, d=64, topics=200, spread=0.35, seed=0):
    """Clustered 'topic' vectors with random lengths (to prove cosine normalisation matters)."""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((topics, d)).astype("float32")
    x = c[rng.integers(0, topics, n)] + spread * rng.standard_normal((n, d)).astype("float32")
    return x * rng.uniform(0.2, 5.0, (n, 1)).astype("float32")


def offline_benchmark(raw: np.ndarray, cfg: Optional[IndexConfig] = None, n_queries: int = 300,
                      baselines=("numpy_lloyd",)) -> dict:
    cfg = cfg or IndexConfig()
    checks: List[dict] = []
    x, keep = prepare_vectors(raw, cfg.metric)
    if len(x) < 2 or n_queries < 1:
        raise ValueError("benchmark requires at least two valid vectors and a positive query count")
    if cfg.metric == "cosine":
        norms = np.linalg.norm(x, axis=1)
        checks.append(_check("normalisation: all norms == 1", float(np.abs(norms - 1).max()), 1e-4,
                             np.abs(norms - 1).max() < 1e-4, "max |norm-1| after preparation"))
        # cosine ranking on raw vectors must equal dot ranking on prepared vectors
        rawn = np.asarray(raw, dtype=np.float64)[keep]
        q_raw = rawn[:5]
        cos_raw = (q_raw @ rawn.T) / np.linalg.norm(q_raw, axis=1, keepdims=True) / np.linalg.norm(rawn, axis=1)[None, :]
        agree = np.mean([set(np.argsort(-cos_raw[i])[:10]) == set(np.argsort(-(x[i] @ x.T))[:10])
                         for i in range(len(q_raw))])
        checks.append(_check("normalisation: dot top-10 == cosine top-10", float(agree), 1.0, agree == 1.0))
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(x))
    nq = min(n_queries, max(1, len(x) // 5))
    q, x = x[order[:nq]], x[order[nq:]]
    nlist = min(cfg.resolve_nlist(len(x)), len(x))
    k = min(cfg.recall_k, len(x))
    _, ex = exact_search(x, q, k, cfg.metric)
    results = {}
    for be in ("auto",) + tuple(baselines):
        r = train_centroids(x, nlist, cfg.metric, be, cfg.nepochs, cfg.seed,
                            max_points_per_centroid=cfg.max_points_per_centroid)
        _, lab = assign(x, r.centroids, cfg.metric)
        s = IVFSearcher(r.centroids, x, lab, metric=cfg.metric)
        p, curve = autotune_nprobe(s, q, ex, k, cfg.target_recall, cfg.nprobe_max, full_curve=True)
        imb, largest, dead = list_balance(np.bincount(lab, minlength=nlist))
        results[r.backend] = {"train_seconds": r.seconds, "mse": quantization_mse(x, r.centroids, cfg.metric),
                              "nprobe_for_target": p, "curve": curve, "imbalance": imb}
    em = next(k for k in results if "emeans" in k)
    em_r = results[em]
    hit = next((c for c in em_r["curve"] if c["nprobe"] == em_r["nprobe_for_target"]), em_r["curve"][-1])
    checks.append(_check(f"recall@{k} at auto nprobe", hit["recall"], cfg.target_recall,
                         hit["recall"] >= cfg.target_recall, f"nprobe={hit['nprobe']}"))
    checks.append(_check("fraction of rows scanned at that nprobe", hit["fraction_scanned"], 0.25,
                         hit["fraction_scanned"] <= 0.25, "work vs. brute force"))
    checks.append(_check("list balance (imbalance factor)", em_r["imbalance"], 3.0, em_r["imbalance"] <= 3.0))
    for b, br in results.items():
        if b == em:
            continue
        ratio = em_r["mse"] / br["mse"] if br["mse"] else (1.0 if not em_r["mse"] else float("inf"))
        checks.append(_check(f"e-means MSE vs {b} (ratio)", ratio, 1.05, ratio <= 1.05,
                             f"train {em_r['train_seconds']:.1f}s vs {br['train_seconds']:.1f}s"))
    return {"checks": checks, "results": results, "nlist": nlist, "rows": len(x) + len(q),
            "indexed_rows": len(x), "query_rows": len(q)}


def drift_simulation(raw: np.ndarray, new_topic_raw: np.ndarray, cfg: Optional[IndexConfig] = None,
                     policy: Optional[ReindexPolicy] = None) -> List[dict]:
    """Shows the re-index trigger firing on new-topic data and staying quiet on same-distribution data."""
    from .state import IndexState, utcnow
    cfg, policy = cfg or IndexConfig(), policy or ReindexPolicy()
    x, _ = prepare_vectors(raw, cfg.metric)
    nlist = cfg.resolve_nlist(len(x))
    r = train_centroids(x, nlist, cfg.metric, cfg.backend, cfg.nepochs, cfg.seed,
                        max_points_per_centroid=cfg.max_points_per_centroid)
    _, lab = assign(x, r.centroids, cfg.metric)
    sizes = np.bincount(lab, minlength=nlist)
    out = []
    for name, recent_raw in (("same distribution", raw[: len(new_topic_raw)]), ("new topics", new_topic_raw)):
        recent, _ = prepare_vectors(recent_raw, cfg.metric)
        st = IndexState(1, "active", cfg.metric, nlist, 8, x.shape[1], r.backend, utcnow().isoformat(), len(x),
                        quantization_mse(x, r.centroids, cfg.metric), 0.95, "", rows_added_since_build=len(recent))
        rep = compute_health(st, r.centroids, sizes, recent, x, lab)
        dec = decide_reindex(rep, policy, st)
        expect = "none" if name == "same distribution" else "reindex"
        out.append(_check(f"drift: {name} -> {expect}", dec.action, expect, dec.action == expect,
                          f"mse_ratio={rep.mse_ratio:.3f}; reasons={dec.reasons}"))
    return out


def live_validation(mgr, n_queries: int = 50, k: int = 10, policy_dry_run: bool = True) -> List[dict]:
    """Compare the deployed index with exact search on the same store."""
    st = mgr.store
    state = st.read_state()
    checks = []
    if state is None:
        return [_check("active index exists", False, True, False)]
    checks.append(_check("active index exists", state.index_version, ">=1", True,
                         f"nlist={state.nlist} nprobe={state.nprobe} backend={state.backend}"))
    x, labels = st.sample_index(state.index_version, 5000)
    if mgr.cfg.metric == "cosine" and len(x):
        dev = float(np.abs(np.linalg.norm(x, axis=1) - 1).max())
        # Eventhouse Vector16 stores bfloat16 (~3 significant digits) -> tolerance 2e-2
        checks.append(_check("stored vectors unit length (cosine)", dev, 2e-2, dev < 2e-2))
    sizes = st.list_sizes(state.index_version, state.nlist)
    indexed = int(sizes.sum())
    total = st.count_source_rows()
    cov = indexed / max(total, 1)
    checks.append(_check("coverage: indexed / source rows", cov, 0.98, cov >= 0.98,
                         f"{indexed:,} of {total:,}; the rest is searched via the exact tail"))
    imb, largest, dead = list_balance(sizes)
    checks.append(_check("imbalance factor", imb, mgr.policy.imbalance_max, imb <= mgr.policy.imbalance_max))
    ids, qraw = st.sample_source(n_queries)
    recalls, t_ann, t_exact = [], [], []
    for qv in qraw:
        t0 = time.time(); a = st.search(qv, k); t_ann.append(time.time() - t0)
        t0 = time.time(); e = st.search_exact(qv, k); t_exact.append(time.time() - t0)
        recalls.append(len(set(a["id"]) & set(e["id"])) / float(k))
    r = float(np.mean(recalls))
    checks.append(_check(f"live recall@{k} vs exact", r, mgr.policy.recall_min, r >= mgr.policy.recall_min,
                         f"{len(recalls)} queries sampled from the source"))
    p50a, p50e = float(np.median(t_ann)), float(np.median(t_exact))
    checks.append(_check("median latency: index vs exact (s)", round(p50a, 3), round(p50e, 3), p50a <= p50e,
                         f"speed-up x{p50e / max(p50a, 1e-9):.1f}"))
    self_hit = np.mean([str(i) in set(st.search(v, k)["id"]) for i, v in zip(ids[:10], qraw[:10])])
    checks.append(_check("a stored vector finds itself", float(self_hit), 1.0, self_hit >= 0.9))
    if policy_dry_run:
        state, report, tuner = mgr.health()
        dec = decide_reindex(report, mgr.policy, state, nprobe_tuner=tuner)
        checks.append(_check("re-index policy (dry run)", dec.action, "none", dec.action == "none",
                             f"reasons={dec.reasons} warnings={dec.warnings}"))
    return checks


def as_table(checks: List[dict]):
    import pandas as pd
    df = pd.DataFrame(checks)
    df["result"] = df["passed"].map({True: "PASS", False: "FAIL"})
    return df[["check", "result", "value", "threshold", "detail"]]
