"""Measure real search latency through the SDK on your Eventhouse (or endpoint).

    python tools/latency_bench.py --endpoint https://<eventhouse>.kusto.fabric.microsoft.com \
        --trusted-kusto-host <approved-eventhouse>.kusto.fabric.microsoft.com \
        --database VectorsDB --index docs --vector-field contentVector --dims 1536 \
        --pages 10 50 100 --iterations 50 [--effort balanced] [--text "sample query"]

Uses DefaultAzureCredential (managed identity, az login, ...). Random unit query vectors
unless --text is given (then the index vectorizer embeds it once and the cache is warm).
Set FABRIC_VECSEARCH_ENABLE_PREVIEW=1 before running with --text.
Prints p50 / p95 for the first page (one search round trip) and for the next page (lookup).
"""
from __future__ import annotations

import argparse
import random
import statistics
import time


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--database")
    ap.add_argument("--trusted-kusto-host", action="append", default=[],
                    help="Exact DNS hostname supplied by the operator (not derived from --endpoint)")
    ap.add_argument("--index", required=True)
    ap.add_argument("--vector-field", required=True)
    ap.add_argument("--dims", type=int, required=True)
    ap.add_argument("--pages", type=int, nargs="+", default=[10, 50, 100])
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--text", default=None)
    ap.add_argument("--filter", default=None)
    a = ap.parse_args()

    from azure.identity import DefaultAzureCredential
    from fabric_vecsearch.preview.documents import SearchClient
    from fabric_vecsearch.preview.documents.credentials import trust_kusto_hosts
    from fabric_vecsearch.preview.documents.models import VectorizableTextQuery, VectorizedQuery

    trust_kusto_hosts(*a.trusted_kusto_host)
    rnd = random.Random(0)
    for page in a.pages:
        client = SearchClient(a.endpoint, a.index, DefaultAzureCredential(), database=a.database, page_size=page)
        first, nxt, server = [], [], []
        for i in range(a.iterations + 3):
            if a.text:
                vq = VectorizableTextQuery(text=a.text, k_nearest_neighbors=page * 2, fields=a.vector_field,
                                           fabric_effort=a.effort)
            else:
                v = [rnd.gauss(0, 1) for _ in range(a.dims)]
                vq = VectorizedQuery(vector=v, k_nearest_neighbors=page * 2, fields=a.vector_field, fabric_effort=a.effort)
            t = time.perf_counter()
            paged = client.search(None, vector_queries=[vq], top=page * 2, filter=a.filter, debug=True)
            pages = paged.by_page()
            list(next(pages))
            t1 = time.perf_counter()
            list(next(pages, iter(())))
            t2 = time.perf_counter()
            if i >= 3:                                  # skip warm-up (token, TLS, plan cache)
                first.append((t1 - t) * 1000)
                nxt.append((t2 - t1) * 1000)
                server.append(paged.get_debug_info().get("retrieve_ms", 0.0))
        print(f"page {page:>3}: first p50 {statistics.median(first):6.1f} ms  p95 {pct(first, 95):6.1f} ms | "
              f"next p50 {statistics.median(nxt):6.1f} ms  p95 {pct(nxt, 95):6.1f} ms | "
              f"engine p50 {statistics.median(server):6.1f} ms")
        client.close()


if __name__ == "__main__":
    main()
