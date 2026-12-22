"""Reciprocal Rank Fusion, as used by Azure AI Search hybrid queries.

    fused(d) = sum over ranked lists L that contain d of  weight_L / (rank_constant + rank_L(d))

rank is 1-based; rank_constant defaults to 60 (AI Search's value). Raw scores from
different retrievers (cosine vs BM25) are never compared directly - only ranks are,
which is why RRF needs no score calibration.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import pandas as pd

RRF_K = 60


def rrf(ranked_lists: Sequence[pd.DataFrame], weights: Sequence[float], names: Sequence[str],
        rank_constant: int = RRF_K) -> pd.DataFrame:
    """Each frame has columns id, score and is already sorted best-first.

    Returns id, score (fused), <name>_score and <name>_rank per input list, best first.
    """
    if len(ranked_lists) != len(weights) or len(weights) != len(names):
        raise ValueError("ranked_lists, weights and names must have the same length")
    fused: Dict[str, float] = {}
    cols: Dict[str, Dict[str, float]] = {}
    for df, w, name in zip(ranked_lists, weights, names):
        if df is None or not len(df):
            continue
        sc, rk = cols.setdefault(f"{name}_score", {}), cols.setdefault(f"{name}_rank", {})
        for r, (i, s) in enumerate(zip(df["id"].astype(str), df["score"]), start=1):
            if i in rk:                     # duplicate id inside one list: keep the best rank
                continue
            rk[i], sc[i] = r, float(s)
            fused[i] = fused.get(i, 0.0) + float(w) / (rank_constant + r)
    if not fused:
        return pd.DataFrame(columns=["id", "score"] + sorted(cols))
    out = pd.DataFrame({"id": list(fused), "score": list(fused.values())})
    for c, m in cols.items():
        out[c] = out["id"].map(m)
    # ties: better best-rank first, then id for determinism
    rank_cols = [c for c in out.columns if c.endswith("_rank")]
    out["_best"] = out[rank_cols].min(axis=1) if rank_cols else 0
    out = out.sort_values(["score", "_best", "id"], ascending=[False, True, True]).drop(columns="_best")
    return out.reset_index(drop=True)


def max_rrf(weights: List[float], rank_constant: int = RRF_K) -> float:
    """Highest possible fused score (rank 1 in every list): useful to set a fused min_score."""
    return sum(weights) / (rank_constant + 1)
