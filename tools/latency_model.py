"""Latency model for Eventhouse IVF search through the client SDK.

ESTIMATES, NOT MEASUREMENTS. Replace the constants with numbers from tools/latency_bench.py
on your own Eventhouse. Anchors:

* Brute-force scan rate: Microsoft's Azure Data Explorer benchmark (Jan 2024) searched
  409.6M 1536-d Vector16 embeddings in 7.6 s on a 29-node cluster with
  series_cosine_similarity  ->  ~1.86M vectors / s / node.
  Its smallest table (25k vectors) took 0.03 s, which bounds the fixed query cost.
* IVF: rows scored = N * nprobe / nlist * 1.15 (list-size imbalance). nlist follows
  fabric_search._indexing IndexConfig (factor x sqrt(N) rounded to a power of 2, max 65536).
* No extent pruning is assumed for `cluster_id in (...)`: the int column is scanned in full
  (cheap), then only the probed rows are decoded and scored.

Usage: python tools/latency_model.py [--nodes 8 29] [--dims 1536]
"""
from __future__ import annotations

import argparse
import math

RATE_PER_NODE = 409.6e6 / 7.6 / 29        # vectors scored per second per node, 1536-d Vector16
# Measured curve from the same benchmark (29 nodes): vectors scanned -> seconds (top-3 query, 1536-d).
BENCH_29 = [(25_000, 0.03), (50_000, 0.035), (100_000, 0.047), (200_000, 0.062), (400_000, 0.094),
            (800_000, 0.125), (1_600_000, 0.14), (3_200_000, 0.15), (6_400_000, 0.19), (12_800_000, 0.35),
            (25_600_000, 0.55), (51_200_000, 1.1), (102_400_000, 2.3), (204_800_000, 3.9), (409_600_000, 7.6)]
BENCH_NODES = 29


def scan_ms(rows: float, nodes: int, dims: int = 1536) -> float:
    """Server time to score `rows` vectors: log-log interpolation of the measured curve, with
    the part above the 30 ms floor scaled by BENCH_NODES / nodes (search time is inversely
    proportional to node count in the same benchmark series) and by dims / 1536."""
    rows = max(rows, 1.0) * dims / 1536
    pts = BENCH_29
    if rows <= pts[0][0]:
        t = pts[0][1]
    elif rows >= pts[-1][0]:
        t = pts[-1][1] * rows / pts[-1][0]
    else:
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= rows <= x1:
                f = (math.log(rows) - math.log(x0)) / (math.log(x1) - math.log(x0))
                t = math.exp(math.log(y0) + f * (math.log(y1) - math.log(y0)))
                break
    floor = pts[0][1]
    return (floor + (t - floor) * BENCH_NODES / nodes) * 1000
INT_SCAN_PER_NODE = 1.0e9                  # cluster_id values filtered per second per node (assumption)
EXTRA_QUERY_MS = 10.0                      # centroid probe, materialize, alive check on top of the scan curve
NETWORK_MS = 6.0                           # same-region round trip on a warm keep-alive connection + 15 KB vector param
DOC_JOIN_MS, PER_DOC_MS = 6.0, 0.12        # page document lookup by id (term index) and per-document cost
CLIENT_PER_DOC_MS = 0.04                   # JSON parse of a ~2 KB chunk in Python
LOOKUP_FIXED_MS = 15.0                     # pages 2+: one small id lookup query
TAIL_ROWS = 10_000                         # rows ingested since the last incremental index run (scanned exactly)
P95_FACTOR, P95_ADD_MS = 1.6, 15.0         # shared-capacity tail latency (assumption)

SCALES = {"1M": 1_000_000, "5M": 5_000_000, "10M": 10_000_000, "300M": 300_000_000}
NLIST_FACTOR = {"1M": 1.0, "5M": 2.0, "10M": 2.0, "300M": 4.0}
NPROBE = {   # typical auto-tuned nprobe per search effort (balanced capped at 128, accurate at 512)
    "1M": {"fast": 12, "balanced": 24, "accurate": 60},
    "5M": {"fast": 24, "balanced": 48, "accurate": 120},
    "10M": {"fast": 32, "balanced": 64, "accurate": 160},
    "300M": {"fast": 32, "balanced": 128, "accurate": 384},
}


def nlist_for(scale: str) -> int:
    raw = NLIST_FACTOR[scale] * math.sqrt(SCALES[scale])
    return int(min(65536, 2 ** round(math.log2(raw))))


def first_page_ms(scale: str, effort: str, nodes: int, page: int, dims: int = 1536) -> dict:
    n, nlist, nprobe = SCALES[scale], nlist_for(scale), NPROBE[scale][effort]
    scored = n * nprobe / nlist * 1.15
    centroids = scan_ms(nlist, max(1, min(nodes, nlist // 4096 + 1)), dims) - BENCH_29[0][1] * 1000 * 0.8
    int_scan = n / (INT_SCAN_PER_NODE * nodes) * 1000
    vectors = scan_ms(scored + TAIL_ROWS, nodes, dims)
    docs = DOC_JOIN_MS + PER_DOC_MS * page
    server = EXTRA_QUERY_MS + max(0.0, centroids) + int_scan + vectors + docs
    total = NETWORK_MS + server + CLIENT_PER_DOC_MS * page
    return {"nlist": nlist, "nprobe": nprobe, "rows_scored": int(scored), "p50": total,
            "p95": total * P95_FACTOR + P95_ADD_MS}


def next_page_ms(page: int) -> dict:
    t = NETWORK_MS + LOOKUP_FIXED_MS + DOC_JOIN_MS + PER_DOC_MS * page + CLIENT_PER_DOC_MS * page
    return {"p50": t, "p95": t * P95_FACTOR + P95_ADD_MS}


def brute_force_ms(scale: str, nodes: int, dims: int = 1536) -> float:
    return NETWORK_MS + scan_ms(SCALES[scale], nodes, dims)


def hot_cache_gb(scale: str, dims: int = 1536, copies: int = 2) -> float:
    return SCALES[scale] * dims * 2 * copies / 1e9      # Vector16 = 2 bytes/dim; source + IVF table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, nargs="+", default=[8, 29])
    ap.add_argument("--dims", type=int, default=1536)
    a = ap.parse_args()
    for nodes in a.nodes:
        print(f"\n=== Eventhouse ~{nodes} nodes, {a.dims}-d, balanced effort (ms) ===")
        print(f"{'chunks':>6} {'nlist':>6} {'nprobe':>6} {'scored':>8} | {'p10 p50':>8} {'p10 p95':>8} | "
              f"{'p100 p50':>8} {'p100 p95':>9} | {'brute':>7} | {'hot GB':>7}")
        for s in SCALES:
            r10 = first_page_ms(s, "balanced", nodes, 10, a.dims)
            r100 = first_page_ms(s, "balanced", nodes, 100, a.dims)
            print(f"{s:>6} {r10['nlist']:>6} {r10['nprobe']:>6} {r10['rows_scored']:>8} | {r10['p50']:>8.0f} "
                  f"{r10['p95']:>8.0f} | {r100['p50']:>8.0f} {r100['p95']:>9.0f} | {brute_force_ms(s, nodes, a.dims):>7.0f} | "
                  f"{hot_cache_gb(s, a.dims):>7.0f}")
        for s in SCALES:
            f = first_page_ms(s, "fast", nodes, 10, a.dims)["p50"]
            acc = first_page_ms(s, "accurate", nodes, 10, a.dims)["p50"]
            print(f"   {s:>5} effort fast {f:.0f} ms / accurate {acc:.0f} ms (page 10, p50)")
    for p in (10, 50, 100):
        r = next_page_ms(p)
        print(f"next page of {p}: p50 {r['p50']:.0f} ms, p95 {r['p95']:.0f} ms")


if __name__ == "__main__":
    main()
