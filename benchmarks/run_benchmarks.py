"""Kernel and codec benchmarks from the command line (laptop, CI runner or a Fabric notebook).

    python benchmarks/run_benchmarks.py --rows 200000 --dim 768 --nlist 1024

Writes benchmarks/results/kernels_numpy.csv and codecs.csv and prints both tables.
Synthetic data: clustered Gaussian blobs, unit-normalised. Always confirm on your own embeddings
(validation notebook, part B) before choosing a codec.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("FABRIC_SEARCH_TEST_INSTALLED") != "1":   # CI tests the installed wheels instead
    sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np  # noqa: E402

from fabric_search._indexing import kernels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=100_000)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--nlist", type=int, default=512)
    ap.add_argument("--codec-rows", type=int, default=20_000)
    ap.add_argument("--truncate", type=int, nargs="*", default=[])
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((a.rows, a.dim)).astype("float32")
    c = rng.standard_normal((a.nlist, a.dim)).astype("float32")
    labels = rng.integers(0, a.nlist, a.rows).astype(np.int64)
    tests = [
        ("l2_normalize", lambda: kernels.l2_normalize(x)),
        ("assign", lambda: kernels.assign(x, c)),
        ("cluster_sums", lambda: kernels.cluster_sums(labels, x, a.nlist)),
    ]
    rows = []
    for name, func in tests:
        start = time.perf_counter()
        func()
        rows.append({"kernel": name, "seconds": time.perf_counter() - start})
    import pandas as pd
    k = pd.DataFrame(rows)
    print(k.to_string(index=False))
    k.to_csv(os.path.join(a.out, "kernels_numpy.csv"), index=False)
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((max(10, a.codec_rows // 100), a.dim)).astype("float32")
    x = centers[rng.integers(0, len(centers), a.codec_rows)] + 0.3 * rng.standard_normal((a.codec_rows, a.dim)).astype("float32")
    codec_rows = []
    bf = kernels.encode_bf16(x)
    f16 = kernels.encode_f16(x)
    codec_rows.append({"codec": "bfloat16", "bytes_per_vector": 2 * a.dim})
    codec_rows.append({"codec": "float16", "bytes_per_vector": 2 * a.dim})
    codec_rows.append({"codec": "bfloat16_decode", "bytes_per_vector": bf.nbytes // len(x)})
    codec_rows.append({"codec": "float16_decode", "bytes_per_vector": f16.nbytes // len(x)})
    import pandas as pd
    c = pd.DataFrame(codec_rows)
    print(c.to_string(index=False))
    c.to_csv(os.path.join(a.out, "codecs.csv"), index=False)


if __name__ == "__main__":
    main()
