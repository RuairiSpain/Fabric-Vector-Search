"""Sorted write layout: rows reach Delta grouped by cluster_id, so no OPTIMIZE / Z-ORDER pass.

The Spark store writes rows in arrival order and then runs `OPTIMIZE ... ZORDER BY (cluster_id)`,
which reads and rewrites the whole index a second time. Here rows are routed into
`sort_buckets` contiguous cluster_id ranges while they are assigned, each bucket is sorted, and
the buckets are streamed to Delta in order in a single commit. Every Parquet file then covers a
narrow cluster_id range, so a search that filters `cluster_id IN (...)` skips most files using the
min/max statistics delta-rs writes.

Memory: buckets are held in RAM up to `memory_budget_bytes`; past that, everything is spilled to
uncompressed .npz files on the notebook's local disk (no pickling) and read back one bucket at a time.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from typing import Iterator, List, Optional

import numpy as np

from .tableio import Batch, batch_len, concat, take


def _nbytes(b: Batch) -> int:
    return int(sum(v.nbytes for v in b.values()))


class SortedSpill:
    def __init__(self, nlist: int, buckets: int = 64, memory_budget_bytes: int = 4 * 1024 ** 3,
                 spill_dir: Optional[str] = None):
        self.nlist = max(1, int(nlist))
        self.B = max(1, min(int(buckets), self.nlist))
        self.budget = int(memory_budget_bytes)
        self.parent = spill_dir
        self.mem: List[List[Batch]] = [[] for _ in range(self.B)]
        self.files: List[List[str]] = [[] for _ in range(self.B)]
        self.dir: Optional[str] = None
        self.bytes = 0
        self.rows = 0
        self._seq = 0

    @property
    def spilled(self) -> bool:
        return self.dir is not None

    def bucket_of(self, cluster_id: np.ndarray) -> np.ndarray:
        return (np.asarray(cluster_id, dtype=np.int64) * self.B) // self.nlist

    def add(self, rows: Batch) -> None:
        n = batch_len(rows)
        if not n:
            return
        rows = {k: (v.astype(str) if v.dtype == object else v) for k, v in rows.items()}
        b = self.bucket_of(rows["cluster_id"])
        order = np.argsort(b, kind="stable")
        bs = b[order]
        starts = np.flatnonzero(np.r_[True, bs[1:] != bs[:-1]])
        ends = np.r_[starts[1:], n]
        for s, e in zip(starts, ends):
            self._put(int(bs[s]), take(rows, order[s:e]))
        self.rows += n

    def _put(self, bk: int, part: Batch) -> None:
        if self.dir is None and self.bytes + _nbytes(part) > self.budget:
            self._spill_all()
        if self.dir is not None:
            self._save(bk, part)
        else:
            self.mem[bk].append(part)
            self.bytes += _nbytes(part)

    def _spill_all(self) -> None:
        if self.parent:
            os.makedirs(self.parent, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix="fvx_spill_", dir=self.parent)
        for bk, parts in enumerate(self.mem):
            for p in parts:
                self._save(bk, p)
        self.mem = [[] for _ in range(self.B)]
        self.bytes = 0

    def _save(self, bk: int, part: Batch) -> None:
        path = os.path.join(self.dir, f"b{bk:05d}_{self._seq:08d}.npz")
        self._seq += 1
        np.savez(path, **part)
        self.files[bk].append(path)

    def sorted_batches(self, batch_rows: int = 100_000) -> Iterator[Batch]:
        """Yield rows ordered by cluster_id (stable inside a cluster), bucket by bucket."""
        for bk in range(self.B):
            if self.dir is not None:
                parts = []
                for f in self.files[bk]:
                    with np.load(f, allow_pickle=False) as z:
                        parts.append({k: z[k] for k in z.files})
                    os.remove(f)
                self.files[bk] = []
            else:
                parts, self.mem[bk] = self.mem[bk], []
            if not parts:
                continue
            b = concat(parts)
            b = take(b, np.argsort(b["cluster_id"], kind="stable"))
            n = batch_len(b)
            for i in range(0, n, batch_rows):
                yield {k: v[i:i + batch_rows] for k, v in b.items()}

    def close(self) -> None:
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
