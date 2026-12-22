"""Index health metrics and the auto-reindex decision.

compute_health() measures, on a sample:
  mse_ratio            quantisation error of recent rows / baseline error at build
  new_rows_fraction    rows added since build / rows at build
  recall               recall@k at the active nprobe for queries drawn from recent rows
  imbalance            FAISS imbalance factor  k * sum(n_i^2) / N^2   (1.0 = even)
  largest_list_ratio   biggest list / mean list size
  dead_list_fraction   lists holding < 10% of the mean list size
  age_days             days since the full build

decide_reindex() turns those into one action using ReindexPolicy thresholds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np

from .config import ReindexPolicy
from .ivf import IVFSearcher, exact_search, recall_at_k, autotune_nprobe
from .state import IndexState, utcnow
from .trainer import assign, quantization_mse


@dataclass
class HealthReport:
    measured_at: str
    index_version: int
    rows_total: int
    mse_recent: Optional[float]
    mse_ratio: Optional[float]
    new_rows_fraction: float
    recall: Optional[float]
    nprobe: int
    imbalance: float
    largest_list_ratio: float
    dead_list_fraction: float
    age_days: float
    sample_rows: int
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ReindexDecision:
    action: str                     # none | tune_nprobe | reindex | alert
    reasons: List[str]
    warnings: List[str]
    new_nprobe: Optional[int] = None

    def as_dict(self) -> dict:
        return asdict(self)


def list_balance(list_sizes: np.ndarray):
    sizes = np.asarray(list_sizes, dtype="float64")
    total = sizes.sum()
    k = len(sizes)
    if total == 0 or k == 0:
        return 1.0, 1.0, 0.0
    imbalance = float(k * (sizes ** 2).sum() / total ** 2)
    mean = total / k
    largest = float(sizes.max() / mean)
    dead = float((sizes < 0.1 * mean).mean())
    return imbalance, largest, dead


def compute_health(state: IndexState, centroids: np.ndarray, list_sizes: np.ndarray,
                   recent_vectors: Optional[np.ndarray] = None,
                   sample_corpus: Optional[np.ndarray] = None,
                   sample_corpus_labels: Optional[np.ndarray] = None,
                   recall_k: int = 10, n_queries: int = 200, seed: int = 0,
                   now: Optional[datetime] = None, recent_offset: Optional[int] = None) -> HealthReport:
    """All vectors passed in must already be prepared (unit length for cosine).

    recent_vectors: sample of rows added since the build (drift signal and query set).
    sample_corpus: random sample of the whole indexed table (+ recent rows), used to
        estimate recall at the active nprobe against exact search on the same sample.
    recent_offset: row of sample_corpus where the recent rows start, when they were appended
        to it. Queries are then corpus rows, and each query's own row is excluded from both
        result lists so it does not count as a found neighbour.
    """
    notes = []
    metric = state.metric
    rows_total = int(np.asarray(list_sizes).sum())
    imbalance, largest, dead = list_balance(list_sizes)
    mse_recent = mse_ratio = None
    if recent_vectors is not None and len(recent_vectors):
        mse_recent = quantization_mse(recent_vectors, centroids, metric)
        mse_ratio = mse_recent / state.baseline_mse if state.baseline_mse > 0 else None
    else:
        notes.append("no recent rows: drift not measured")
    recall = None
    if sample_corpus is not None and len(sample_corpus) > recall_k * 10:
        rng = np.random.default_rng(seed)
        labels = sample_corpus_labels
        if labels is None:
            _, labels = assign(sample_corpus, centroids, metric)
        n_c = len(sample_corpus)
        if recent_vectors is not None and len(recent_vectors) and recent_offset is not None:
            pool = np.arange(recent_offset, min(n_c, recent_offset + len(recent_vectors)))
        elif recent_vectors is not None and len(recent_vectors):
            pool = None
        else:
            pool = np.arange(n_c)
        searcher = IVFSearcher(centroids, sample_corpus, labels, metric=metric)
        if pool is None:                       # recent rows are not in the corpus: no self-match
            q = recent_vectors[rng.choice(len(recent_vectors), min(n_queries, len(recent_vectors)), replace=False)]
            _, exact_ids = exact_search(sample_corpus, q, recall_k, metric)
            _, ivf_ids, _ = searcher.search(q, recall_k, state.nprobe)
            recall = recall_at_k(ivf_ids, exact_ids, recall_k)
        else:
            q_idx = rng.choice(pool, min(n_queries, len(pool)), replace=False)
            q = sample_corpus[q_idx]
            _, exact_ids = exact_search(sample_corpus, q, recall_k + 1, metric)
            _, ivf_ids, _ = searcher.search(q, recall_k + 1, state.nprobe)
            recall = recall_at_k(ivf_ids, exact_ids, recall_k, exclude=q_idx)
        notes.append(f"recall estimated on a {len(sample_corpus)}-row sample with {len(q)} queries")
    else:
        notes.append("no sample corpus: recall not measured")
    new_frac = state.rows_added_since_build / max(state.rows_at_build, 1)
    return HealthReport(
        measured_at=(now or utcnow()).isoformat(), index_version=state.index_version,
        rows_total=rows_total, mse_recent=mse_recent, mse_ratio=mse_ratio,
        new_rows_fraction=float(new_frac), recall=recall, nprobe=state.nprobe,
        imbalance=imbalance, largest_list_ratio=largest, dead_list_fraction=dead,
        age_days=state.age_days(now), sample_rows=0 if sample_corpus is None else len(sample_corpus),
        notes=notes)


def decide_reindex(report: HealthReport, policy: ReindexPolicy, state: IndexState,
                   last_reindex_at: Optional[datetime] = None, now: Optional[datetime] = None,
                   nprobe_tuner=None) -> ReindexDecision:
    """Apply the admin thresholds.

    nprobe_tuner: optional callable(target_recall) -> (nprobe, recall) used when only
    recall is low; raising nprobe is cheaper than a rebuild.
    """
    now = now or utcnow()
    reasons, warnings = [], []
    if policy.mode == "off":
        return ReindexDecision("none", [], ["policy mode is off"])

    def chk(value, warn, hard, label, higher_is_bad=True):
        if value is None:
            return
        bad = value > hard if higher_is_bad else value < hard
        w = value > warn if higher_is_bad else value < warn
        if bad:
            reasons.append(f"{label}={value:.3f} breaches {hard}")
        elif w:
            warnings.append(f"{label}={value:.3f} past warning level {warn}")

    drift_ok = True
    if report.mse_ratio is not None and report.new_rows_fraction * state.rows_at_build >= policy.min_new_rows_for_check:
        before = len(reasons)
        chk(report.mse_ratio, policy.mse_ratio_warn, policy.mse_ratio_max, "mse_ratio")
        drift_ok = len(reasons) == before
    chk(report.new_rows_fraction, policy.new_rows_fraction_warn, policy.new_rows_fraction_max, "new_rows_fraction")
    chk(report.imbalance, policy.imbalance_warn, policy.imbalance_max, "imbalance")
    if report.largest_list_ratio > policy.largest_list_ratio_max:
        reasons.append(f"largest_list_ratio={report.largest_list_ratio:.1f} breaches {policy.largest_list_ratio_max}")
    chk(report.dead_list_fraction, policy.dead_list_fraction_warn, policy.dead_list_fraction_max, "dead_list_fraction")
    if policy.max_index_age_days and report.age_days > policy.max_index_age_days:
        reasons.append(f"age_days={report.age_days:.1f} breaches {policy.max_index_age_days}")

    recall_low = report.recall is not None and report.recall < policy.recall_min
    if report.recall is not None and not recall_low and report.recall < policy.recall_warn:
        warnings.append(f"recall={report.recall:.3f} past warning level {policy.recall_warn}")

    new_nprobe = None
    if recall_low:
        if not reasons and drift_ok and policy.allow_nprobe_autotune and nprobe_tuner is not None:
            p, r = nprobe_tuner(policy.recall_min)
            if r >= policy.recall_min and p != state.nprobe:
                return ReindexDecision("tune_nprobe", [f"recall={report.recall:.3f} < {policy.recall_min}; nprobe {state.nprobe}->{p} restores recall {r:.3f}"], warnings, p)
        reasons.append(f"recall={report.recall:.3f} breaches {policy.recall_min}")

    if not reasons:
        return ReindexDecision("none", [], warnings)
    if last_reindex_at is not None:
        hours = (now - last_reindex_at).total_seconds() / 3600.0
        if hours < policy.min_hours_between_reindex:
            warnings.append(f"re-index suppressed: last full build {hours:.1f} h ago (< {policy.min_hours_between_reindex} h)")
            return ReindexDecision("alert", reasons, warnings)
    if policy.mode == "recommend":
        return ReindexDecision("alert", reasons, warnings)
    return ReindexDecision("reindex", reasons, warnings)
