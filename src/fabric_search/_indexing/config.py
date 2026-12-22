"""Configuration objects. Everything an admin may want to tune lives here."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Optional

SUPPORTED_METRICS = ("cosine", "euclidean")
EFFORT_LEVELS = ("fast", "balanced", "accurate")

# Build effort ~ AI Search efConstruction: more training work, better clusters, slower build.
BUILD_EFFORT_PRESETS = {
    #            e-means passes  sample rows per list  passes when warm-starting a re-index
    "fast":     {"nepochs": 2.0, "max_points_per_centroid": 64,  "warm_start_nepochs": 2.0},
    "balanced": {"nepochs": 5.0, "max_points_per_centroid": 256, "warm_start_nepochs": 3.0},
    "accurate": {"nepochs": 8.0, "max_points_per_centroid": 512, "warm_start_nepochs": 5.0},
}
# Search effort ~ AI Search efSearch: the recall target nprobe is tuned to, and its ceiling.
SEARCH_EFFORT_PRESETS = {
    "fast":     {"target_recall": 0.90, "nprobe_max": 32},
    "balanced": {"target_recall": 0.95, "nprobe_max": 128},
    "accurate": {"target_recall": 0.98, "nprobe_max": 512},
}
# Per-query override: multiplies the tuned nprobe for one call (no rebuild).
QUERY_EFFORT_NPROBE_FACTOR = {"fast": 0.5, "balanced": 1.0, "accurate": 2.0}


@dataclass
class IndexConfig:
    """How the index is built and searched.

    metric: "cosine" (default, semantic similarity) or "euclidean".
        With "cosine" every vector (corpus and query) is L2-normalised to length 1
        before training, assignment and search, and centroids are kept on the unit
        sphere. Dot product of unit vectors == cosine similarity, so clustering and
        search agree with what users expect from a cosine search.
    nlist: number of clusters (IVF lists). None = automatic from row count.
    nprobe: clusters searched per query. None = auto-tuned at build time to reach
        target_recall on a validation sample.
    build_effort / search_effort: "fast" | "balanced" | "accurate" presets (see
        BUILD_EFFORT_PRESETS / SEARCH_EFFORT_PRESETS). They fill only the settings
        you leave as None, so an explicit value always wins over the preset.
    warm_start: on a re-index, start training from the active index's centroids
        and run warm_start_nepochs passes instead of nepochs (same nlist/metric/dim only).
    """

    metric: str = "cosine"
    nlist: Optional[int] = None
    nlist_factor: float = 1.0          # auto nlist = nlist_factor * sqrt(n), rounded to a power of 2 (raise to 2-4 above ~10M rows)
    nlist_min: int = 16
    nlist_max: int = 65536
    nprobe: Optional[int] = None
    # effort presets (like AI Search efConstruction / efSearch)
    build_effort: str = "balanced"     # fast | balanced | accurate
    search_effort: str = "balanced"    # fast | balanced | accurate
    nprobe_max: Optional[int] = None   # preset: 32 / 128 / 512
    target_recall: Optional[float] = None  # recall@k target for nprobe auto-tuning; preset: 0.90 / 0.95 / 0.98
    recall_k: int = 10
    # training
    backend: str = "auto"              # auto | faiss_emeans | builtin_emeans | faiss_kmeans
    nepochs: Optional[float] = None    # e-means passes; preset: 2 / 5 / 8 (FAISS default is 5)
    balanced: bool = False             # balanced e-means (Euclidean only; FAISS >= 1.16)
    max_points_per_centroid: Optional[int] = None  # training sample cap = this * nlist; preset: 64 / 256 / 512
    warm_start: bool = True            # re-index starts from the previous centroids
    warm_start_nepochs: Optional[float] = None     # preset: 2 / 3 / 5
    # warm start only when the old centroids still fit: quantisation error of the new
    # sample under the old centroids / error at the old build. Above this, train cold.
    warm_start_max_mse_ratio: float = 2.0
    seed: int = 1234
    # validation sample used for auto-tuning and health checks
    validation_queries: int = 500
    validation_corpus_max: int = 200_000
    # below this many rows an index is not worth it: search falls back to brute force
    min_rows_for_index: int = 50_000
    # Eventhouse: the watermark trails now() by this much; newer rows are searched brute-force
    # ("tail"). None keeps the store's own setting (EventhouseStore(watermark_lag_minutes=5)).
    watermark_lag_minutes: Optional[int] = None

    def __post_init__(self) -> None:
        if self.metric not in SUPPORTED_METRICS:
            raise ValueError(f"metric must be one of {SUPPORTED_METRICS}, got {self.metric!r}")
        for name in ("build_effort", "search_effort"):
            if getattr(self, name) not in EFFORT_LEVELS:
                raise ValueError(f"{name} must be one of {EFFORT_LEVELS}, got {getattr(self, name)!r}")
        for key, val in BUILD_EFFORT_PRESETS[self.build_effort].items():
            if getattr(self, key) is None:
                setattr(self, key, val)
        for key, val in SEARCH_EFFORT_PRESETS[self.search_effort].items():
            if getattr(self, key) is None:
                setattr(self, key, val)
        if not 0 < self.target_recall <= 1:
            raise ValueError("target_recall must be in (0, 1]")
        if self.balanced and self.metric == "cosine":
            # FAISS balanced e-means is Euclidean only; on unit vectors we still
            # train Euclidean and re-project centroids to the sphere afterwards.
            pass

    def effective_settings(self) -> dict:
        """The values the presets resolved to (for logs and docs)."""
        keys = ["build_effort", "search_effort", "nepochs", "max_points_per_centroid", "warm_start",
                "warm_start_nepochs", "warm_start_max_mse_ratio", "target_recall", "nprobe_max", "nlist", "nlist_factor", "nprobe"]
        return {k: getattr(self, k) for k in keys}

    @property
    def normalize(self) -> bool:
        return self.metric == "cosine"

    def resolve_nlist(self, n_rows: int) -> int:
        if self.nlist:
            return int(self.nlist)
        raw = self.nlist_factor * math.sqrt(max(n_rows, 1))
        p2 = 2 ** int(round(math.log2(max(raw, 1))))
        # never more lists than rows / 39 (FAISS warns below 39 training points per centroid)
        cap = max(self.nlist_min, n_rows // 39)
        return int(min(self.nlist_max, max(self.nlist_min, min(p2, cap))))

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "IndexConfig":
        return cls(**json.loads(s))


@dataclass
class ReindexPolicy:
    """Admin thresholds that decide when the index is no longer accurate.

    A *hard* breach of any threshold triggers a full re-index (mode="auto") or an
    alert (mode="recommend"). A *warn* breach is logged only. See
    docs/05-reindex-policy-and-thresholds.md for guidance on each value.
    """

    mode: str = "auto"                       # auto | recommend | off
    # 1. data drift: quantisation error of recent data vs. error measured at build time
    mse_ratio_warn: float = 1.10
    mse_ratio_max: float = 1.20
    # 2. growth: rows added incrementally since the last full build / rows at build time
    new_rows_fraction_warn: float = 0.25
    new_rows_fraction_max: float = 0.50
    # 3. accuracy: estimated recall@k at the active nprobe on recent queries
    recall_warn: float = 0.93
    recall_min: float = 0.90
    # 4. balance: FAISS imbalance factor (1.0 = perfectly even lists)
    imbalance_warn: float = 2.0
    imbalance_max: float = 3.0
    largest_list_ratio_max: float = 10.0     # biggest list / mean list size
    # 5. dead lists: fraction of lists holding < 10% of the mean list size.
    #    Wasted lists cost little accuracy, so this is mostly a warning signal.
    dead_list_fraction_warn: float = 0.20
    dead_list_fraction_max: float = 0.50
    # 6. age
    max_index_age_days: float = 30.0         # 0 disables
    # guards
    min_hours_between_reindex: float = 12.0
    min_new_rows_for_check: int = 1_000      # skip drift maths when almost nothing changed
    # cheaper remedy first: if only recall is low and drift is fine, raise nprobe
    allow_nprobe_autotune: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "recommend", "off"):
            raise ValueError("mode must be auto | recommend | off")

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "ReindexPolicy":
        return cls(**json.loads(s))
