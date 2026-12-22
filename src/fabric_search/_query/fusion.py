"""Reciprocal rank fusion (RRF), the method Azure AI Search uses for hybrid queries.

    fused(d) = sum over the ranked lists that contain d of  weight / (rank_constant + rank)

Ranks start at 1. Only ranks are compared, so vector and BM25 scores need no calibration.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

RRF_K = 60
Ranked = List[Tuple[str, float]]        # (id, score), best first


def rrf(ranked_lists: Sequence[Ranked], weights: Sequence[float], rank_constant: int = RRF_K) -> Ranked:
    """Fuse ranked lists; equal scores are ordered by id. A repeated id keeps its best rank in each list."""
    if len(ranked_lists) != len(weights):
        raise ValueError("ranked_lists and weights must have the same length")
    fused: Dict[str, float] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, i in enumerate(dict.fromkeys(str(i) for i, _ in ranked), start=1):
            fused[i] = fused.get(i, 0.0) + float(weight) / (rank_constant + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
