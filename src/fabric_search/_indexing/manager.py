"""VectorIndexManager: the one object notebooks use.

    mgr = VectorIndexManager(store, IndexConfig(metric="cosine"), ReindexPolicy())
    mgr.full_index()          # build (or rebuild) a new version and swap it in
    mgr.incremental_index()   # partial index: only rows that arrived since the watermark
    mgr.maintain()            # scheduled: incremental + health check + auto re-index per policy
    mgr.search(vec, k=10)     # approximate search (fresh rows included via the exact tail)

Maintenance takes the store's lease and checks ownership and active state at publication.
The guarantees across processes depend on the store; see the architecture notes.
"""
from __future__ import annotations

import os
import socket
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from .config import QUERY_EFFORT_NPROBE_FACTOR, IndexConfig, ReindexPolicy
from .health import compute_health, decide_reindex
from .ivf import IVFSearcher, autotune_nprobe, exact_search, recall_at_k
from .state import IndexState, parse_iso, utcnow
from .stores.base import ChangeFeedUnavailable, IndexBusyError, StaleStateError
from .trainer import assign, quantization_mse, train_centroids
from .vectors import prepare_vectors


def _parse_ts(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        d = parse_iso(s)
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class VectorIndexManager:
    """Trains, extends, checks and publishes the vector index of one store."""

    def __init__(self, store, config: Optional[IndexConfig] = None, policy: Optional[ReindexPolicy] = None,
                 train_sample_max_bytes: int = 2 * 1024 ** 3, keep_versions: int = 2, verbose: bool = True,
                 lock_ttl_minutes: int = 240, reconcile_deletes: bool = True):
        """train_sample_max_bytes caps the rows sampled to the driver for training and validation
        (rows x dim x 4 bytes), so a large table cannot exhaust driver memory.
        lock_ttl_minutes: a lease not renewed for this long is treated as abandoned (crashed job).
        A running job renews its lease in the background every quarter of this time.
        reconcile_deletes: maintain() removes index rows whose source row is gone."""
        self.store = store
        self.cfg = config or IndexConfig()
        self.policy = policy or ReindexPolicy()
        self.store.metric = self.cfg.metric
        if self.cfg.watermark_lag_minutes is not None and hasattr(self.store, "lag"):
            self.store.lag = int(self.cfg.watermark_lag_minutes)
        self.train_sample_max_bytes = int(train_sample_max_bytes)
        self.keep_versions = max(1, int(keep_versions))
        self.verbose = verbose
        self.lock_ttl_minutes = int(lock_ttl_minutes)
        self.reconcile = reconcile_deletes
        self._owner = None
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._heartbeat_seconds = max(1.0, self.lock_ttl_minutes * 60 / 4)
        self._lease_write = threading.Lock()     # a renewal must not overlap a publication: both write the lease

    def _say(self, *a):
        if self.verbose:
            print("[vecindex]", *a)

    # ------------------------------------------------------------------ coordination
    @contextmanager
    def _locked(self, op: str):
        """Hold the lease for op; only the same thread may re-enter."""
        if not self._thread_lock.acquire(blocking=False):
            raise IndexBusyError(f"{op}: another thread holds this manager's index lease")
        try:
            outer = self._lock_depth == 0
            if outer:
                owner = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"
                if not self.store.acquire_lock(owner, op, self.lock_ttl_minutes):
                    raise IndexBusyError(f"{op}: another job holds the index lease; try again later")
                self._owner = owner
            self._lock_depth += 1
            stop = None
            try:
                if outer:
                    stop = self._start_heartbeat(owner, op)
                    with self._lease_write:
                        self.store.recover_publication(self._owner)
                yield
            finally:
                self._lock_depth -= 1
                if outer:
                    if stop is not None:
                        stop()
                    self._release_lease()
        finally:
            self._thread_lock.release()

    def _start_heartbeat(self, owner: str, op: str):
        """Renew the lease in the background, so a job may run longer than the TTL. Returns stop()."""
        done = threading.Event()

        def beat():
            while not done.wait(self._heartbeat_seconds):
                try:
                    with self._lease_write:
                        if done.is_set():
                            return
                        if not self.store.renew_lock(owner, op, self.lock_ttl_minutes):
                            self._say("the index lease was lost; this job stops at its next check")
                            return
                except Exception as e:  # noqa: BLE001 - tried again at the next beat
                    self._say(f"could not renew the index lease ({e}); will try again")

        t = threading.Thread(target=beat, name="vecindex-lease", daemon=True)
        t.start()

        def stop():
            done.set()
            t.join(timeout=60)
        return stop

    def _release_lease(self):
        try:
            self.store.release_lock(self._owner)
        except Exception as e:
            self._say(f"could not release the lease ({e}); check the store's recovery requirements")
        finally:
            self._owner = None

    def _check_lease(self):
        if not self._owner or not self.store.holds_lock(self._owner):
            raise StaleStateError("index lease was lost; refusing to mutate the index")

    def _check_active(self, expected: Optional[IndexState]) -> None:
        cur = self.store.read_state()
        if cur != expected:
            raise StaleStateError("active index state changed; refusing to publish stale state")

    def _commit(self, state: IndexState, expected: Optional[IndexState] = None) -> None:
        if expected is None:
            expected = state
        self._check_active(expected)
        self._check_lease()
        with self._lease_write:
            self.store.publish_watermark(state, expected, self._owner)

    # ------------------------------------------------------------------ full index
    def _sample_budget(self, prev: Optional[IndexState], watermark, want_train: int, want_val: int, nlist: int):
        """Fit the training + validation sample to train_sample_max_bytes BEFORE collecting it."""
        d = prev.dim if prev is not None and prev.dim else None
        if not d:
            _, probe = self.store.sample_source(64, until=watermark)
            if probe is None or len(probe) == 0:
                raise RuntimeError("the source table has no vectors to index")
            d = int(probe.shape[1])
        max_rows = max(1, self.train_sample_max_bytes // (4 * d))
        if want_train + want_val > max_rows:
            want_val = min(want_val, max_rows // 5)
            want_train = max_rows - want_val
            self._say(f"sample capped at {max_rows:,} rows ({self.train_sample_max_bytes / 2**30:.1f} GiB at dim {d}); "
                      f"raise train_sample_max_bytes for more")
        if want_train < nlist:
            raise RuntimeError(f"train_sample_max_bytes allows {want_train:,} training rows, fewer than nlist={nlist}; "
                               "raise train_sample_max_bytes or set a smaller nlist")
        if want_train < 39 * nlist:
            self._say(f"only {want_train / nlist:.0f} training rows per list (39+ recommended)")
        return want_train, want_val

    def _next_version(self, prev: Optional[IndexState]) -> int:
        """Above every version that exists, so a rebuild never reuses a version's tables."""
        top = prev.index_version if prev else 0
        existing = self.store.list_versions()
        return max([top, self.store.generation_floor()] + list(existing or [])) + 1

    def full_index(self, reason: str = "manual", force: bool = False) -> IndexState:
        with self._locked("full_index"):
            return self._full_index(reason, force)

    def _full_index(self, reason: str, force: bool) -> IndexState:
        cfg, st = self.cfg, self.store
        prev = st.read_state()
        watermark = st.capture_watermark()
        n = st.count_source_rows()
        if n < cfg.min_rows_for_index and not force:
            msg = (f"{n} rows < min_rows_for_index={cfg.min_rows_for_index}: exact search is fast enough. "
                   "Use search_exact, or pass force=True to build anyway.")
            st.log("skip_full_index", prev.index_version if prev else 0, {"rows": n, "reason": msg})
            raise RuntimeError(msg)
        nlist = cfg.resolve_nlist(n)
        want_train = min(n, cfg.max_points_per_centroid * nlist)
        want_val = min(cfg.validation_corpus_max, max(n // 10, 10 * cfg.validation_queries))
        want_train, want_val = self._sample_budget(prev, watermark, want_train, want_val, nlist)
        self._say(f"rows={n:,} nlist={nlist} sampling {want_train + want_val:,} rows")
        ids, raw = st.sample_source(want_train + want_val, until=watermark)
        x, _ = prepare_vectors(raw, cfg.metric)
        d = x.shape[1]
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(len(x))
        n_val = min(want_val, len(x) // 5)
        val, tr_x = x[perm[:n_val]], x[perm[n_val:]]
        del x, raw
        init, nepochs = None, cfg.nepochs
        if (cfg.warm_start and prev is not None and prev.nlist == nlist and prev.dim == d
                and prev.metric == cfg.metric):
            try:
                init = st.load_centroids(prev.index_version)
            except Exception as e:                       # old version gone: train cold
                self._say(f"warm start unavailable ({e}); training cold")
                init = None
            if init is not None and prev.baseline_mse:
                fit = quantization_mse(val, init, cfg.metric) / prev.baseline_mse
                if fit > cfg.warm_start_max_mse_ratio:
                    self._say(f"data moved too far for a warm start (mse ratio {fit:.2f} > "
                              f"{cfg.warm_start_max_mse_ratio}); training cold")
                    init = None
            if init is not None:
                nepochs = cfg.warm_start_nepochs
        res = train_centroids(tr_x, nlist, cfg.metric, cfg.backend, nepochs, cfg.seed, cfg.balanced,
                              cfg.max_points_per_centroid, init=init)
        mode = "warm" if res.recipe.get("warm_start") else "cold"
        self._say(f"trained {nlist} centroids ({mode}, {nepochs} passes, build_effort={cfg.build_effort}) "
                  f"on {res.train_rows:,} rows with {res.backend} in {res.seconds:.1f}s")

        self._check_active(prev)
        self._check_lease()
        version = self._next_version(prev)
        self._check_lease()
        st.create_version(version)
        self._check_lease()
        st.write_centroids(version, res.centroids)
        self._check_lease()
        rows = st.assign_and_write(version, res.centroids, None, watermark)
        self._check_lease()
        st.finalize_layout(version)
        self._say(f"indexed {rows:,} rows into version {version}")

        nprobe, recall, curve = self._tune(res.centroids, val)
        baseline_mse = quantization_mse(val, res.centroids, cfg.metric)
        state = IndexState(index_version=version, status="building", metric=cfg.metric, nlist=nlist,
                           nprobe=nprobe, dim=d, backend=res.backend, built_at=utcnow().isoformat(),
                           rows_at_build=rows, baseline_mse=baseline_mse, baseline_recall=recall,
                           watermark=watermark, config_json=cfg.to_json(),
                           extra={"build_watermark": watermark, "reason": reason, "recipe": res.recipe,
                                  "train_seconds": res.seconds, "nprobe_curve": curve})
        self._check_active(prev)
        self._check_lease()
        with self._lease_write:
            st.publish_activation(state, prev, self._owner)
        st.log("full_index", version, {"rows": rows, "nlist": nlist, "nprobe": nprobe, "recall": recall,
                                       "baseline_mse": baseline_mse, "backend": res.backend, "reason": reason,
                                       "train_mode": mode, "effort": cfg.effective_settings()})
        self._drop_old(version, expected=IndexState.from_json(state.to_json()))
        self._say(f"version {version} active: nprobe={nprobe} est. recall@{cfg.recall_k}={recall:.3f}")
        return state

    def _drop_old(self, active: int, *, expected: Optional[IndexState] = None) -> None:
        current = self.store.read_state()
        if current is None or current.index_version != active or (expected is not None and current != expected):
            return  # publication is not confirmed
        expected = IndexState.from_json(current.to_json())
        try:
            if self.store.tracks_published_versions:
                inventory = self.store.published_versions()
                prior = sorted({v for v in inventory or [] if v != active}, reverse=True)
                old = prior[self.keep_versions - 1:] if inventory is not None and active in inventory else []
            else:
                keep_from = active - self.keep_versions + 1
                old = [v for v in self.store.list_versions() or [] if v < keep_from]
        except Exception as e:
            self._say(f"old versions were not cleaned up ({e})")
            return
        for v in sorted(old):
            self._check_active(expected)
            self._check_lease()
            try:
                self.store.drop_retained_version(v, expected, self._owner)
            except StaleStateError:
                raise
            except Exception as e:
                self._say(f"could not drop version {v}: {e}")

    def _tune(self, centroids, val):
        """nprobe tuning on the validation sample. Queries are rows of that sample, so each
        query's own row is excluded from both result lists (it is not a found neighbour)."""
        cfg = self.cfg
        _, labels = assign(val, centroids, cfg.metric)
        searcher = IVFSearcher(centroids, val, labels, metric=cfg.metric)
        rng = np.random.default_rng(cfg.seed + 1)
        q_idx = rng.choice(len(val), min(cfg.validation_queries, len(val)), replace=False)
        q = val[q_idx]
        _, exact_ids = exact_search(val, q, cfg.recall_k + 1, cfg.metric)
        if cfg.nprobe:
            _, ids, _ = searcher.search(q, cfg.recall_k + 1, cfg.nprobe)
            return cfg.nprobe, recall_at_k(ids, exact_ids, cfg.recall_k, exclude=q_idx), []
        p, curve = autotune_nprobe(searcher, q, exact_ids, cfg.recall_k, cfg.target_recall, cfg.nprobe_max,
                                   exclude=q_idx)
        rec = next((c["recall"] for c in curve if c["nprobe"] == p), curve[-1]["recall"])
        return p, rec, curve

    # ------------------------------------------------------------------ partial index
    def incremental_index(self) -> int:
        with self._locked("incremental_index"):
            try:
                return self._incremental_index()
            except ChangeFeedUnavailable as e:
                self._say(f"changes since the watermark cannot be read ({e}); rebuilding")
                state = self.store.read_state()
                self.store.log("change_feed_unavailable", state.index_version if state else 0, {"error": str(e)})
                self._full_index(reason=f"change feed unavailable: {e}", force=True)
                return 0

    def _incremental_index(self) -> int:
        st = self.store
        expected = st.read_state()
        if expected is None:
            raise RuntimeError("no active index; run full_index first")
        state = IndexState.from_json(expected.to_json())
        c = st.load_centroids(state.index_version)
        new_wm = st.capture_watermark()
        self._check_lease()
        rows = 0
        extra = state.extra if state.extra is not None else {}
        policy_at = extra.get("policy_enabled_at")
        if (getattr(st, "assign_mode", None) == "ingest" and policy_at
                and not getattr(st, "requires_ingest_replay", False)):
            # rows after policy_at are assigned by the update policy; catch up the gap once
            a, p = _parse_ts(state.watermark), _parse_ts(policy_at)
            if a and p and a < p and not extra.get("catchup_done"):
                rows = st.assign_and_write(state.index_version, c, state.watermark, policy_at)
                extra["catchup_done"] = True
            nw = _parse_ts(new_wm)
            if nw is not None and p is not None and nw < p:
                new_wm = policy_at                       # never move the watermark back into the caught-up range
        else:
            rows = st.assign_and_write(state.index_version, c, state.watermark, new_wm)
        state.extra = extra
        state.rows_added_since_build += int(rows)
        state.watermark = new_wm
        self._commit(state, expected)
        st.log("incremental_index", state.index_version, {"rows": rows, "watermark": new_wm})
        self._say(f"partial index: {rows:,} rows added to version {state.index_version}")
        return rows

    # ------------------------------------------------------------------ health / maintain
    def health(self):
        st, cfg = self.store, self.cfg
        state = st.read_state()
        if state is None:
            raise RuntimeError("no active index; run full_index first")
        c = st.load_centroids(state.index_version)
        sizes = st.list_sizes(state.index_version, state.nlist)
        since = st.drift_since(state)
        recent_raw = st.sample_recent_source(since, cfg.validation_queries * 4) if since else None
        recent = None
        if recent_raw is not None and len(recent_raw) and recent_raw.shape[1] == state.dim:
            recent, _ = prepare_vectors(recent_raw, cfg.metric)
        corpus, labels = st.sample_index(state.index_version, cfg.validation_corpus_max)
        offset = None
        if recent is not None and len(recent):
            _, rl = assign(recent, c, cfg.metric)
            offset = len(corpus)
            corpus = np.vstack([corpus, recent]) if len(corpus) else recent
            labels = np.concatenate([labels, rl]) if len(labels) else rl
        report = compute_health(state, c, sizes, recent, corpus if len(corpus) else None, labels,
                                cfg.recall_k, min(cfg.validation_queries, 300), recent_offset=offset)

        def tuner(target):
            s = IVFSearcher(c, corpus, labels, metric=cfg.metric)
            pool = np.arange(offset, len(corpus)) if offset is not None else np.arange(len(corpus))
            rng = np.random.default_rng(7)
            q_idx = rng.choice(pool, min(300, len(pool)), replace=False)
            _, ex = exact_search(corpus, corpus[q_idx], cfg.recall_k + 1, cfg.metric)
            p, curve = autotune_nprobe(s, corpus[q_idx], ex, cfg.recall_k, target, cfg.nprobe_max, exclude=q_idx)
            return p, next((x["recall"] for x in curve if x["nprobe"] == p), 0.0)

        return state, report, tuner

    def maintain(self, run_incremental: bool = True) -> dict:
        """Scheduled entry point: partial index, delete reconciliation, health check, act on the policy."""
        with self._locked("maintain"):
            st = self.store
            out = {}
            if run_incremental:
                out["incremental_rows"] = self.incremental_index()
            if self.reconcile:
                state = st.read_state()
                if state is not None:
                    self._check_lease()
                    out["deleted_rows_removed"] = int(st.reconcile_deletes(state.index_version) or 0)
                    self._check_lease()
                    out["duplicate_ids_compacted"] = int(st.collapse_duplicates(state.index_version) or 0)
            state, report, tuner = self.health()
            last_build = _parse_ts(state.built_at)
            decision = decide_reindex(report, self.policy, state, last_build, nprobe_tuner=tuner)
            out["health"], out["decision"] = report.as_dict(), decision.as_dict()
            st.log("health", state.index_version, out)
            self._say(f"decision: {decision.action} {decision.reasons} warnings={decision.warnings}")
            if decision.action == "tune_nprobe":
                tuned = IndexState.from_json(state.to_json())
                tuned.nprobe = int(decision.new_nprobe)
                self._commit(tuned, state)
                st.log("tune_nprobe", state.index_version, {"nprobe": tuned.nprobe, "previous": state.nprobe})
            elif decision.action == "reindex":
                new_state = self._full_index(reason="auto: " + "; ".join(decision.reasons), force=False)
                out["new_version"] = new_state.index_version
            return out

    def delete_ids(self, ids, purge: bool = False) -> int:
        """Remove ids from every index version now (e.g. an erasure request). purge=True runs a hard
        purge where the store supports it (Eventhouse .purge needs the database admin role)."""
        fn = getattr(self.store, "delete_ids", None)
        if fn is None:
            raise NotImplementedError("this store removes deleted rows through its change feed")
        with self._locked("delete_ids"):
            self._check_lease()
            return int(fn(list(ids), purge=purge))

    # ------------------------------------------------------------------ search
    def search(self, query, k: int = 10, nprobe: Optional[int] = None, effort: Optional[str] = None):
        """Approximate search. effort="fast"|"balanced"|"accurate" scales the tuned nprobe
        for this call only (x0.5 / x1 / x2, like raising efSearch); an explicit nprobe wins."""
        q = np.asarray(query, dtype="float32")
        if q.ndim != 1 or not np.isfinite(q).all():
            raise ValueError("query must be one finite vector")
        if nprobe is None and effort is not None:
            if effort not in QUERY_EFFORT_NPROBE_FACTOR:
                raise ValueError(f"effort must be one of {tuple(QUERY_EFFORT_NPROBE_FACTOR)}")
            state = self.store.read_state()
            nprobe = int(min(state.nlist, max(1, round(state.nprobe * QUERY_EFFORT_NPROBE_FACTOR[effort]))))
        return self.store.search(q, k, nprobe)

    def search_exact(self, query, k: int = 10):
        q = np.asarray(query, dtype="float32")
        if q.ndim != 1 or not np.isfinite(q).all():
            raise ValueError("query must be one finite vector")
        return self.store.search_exact(q, k)
