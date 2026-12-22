"""Kernel and codec benchmarks from the command line (laptop, CI runner or a Fabric notebook).

    python benchmarks/run_benchmarks.py --rows 200000 --dim 768 --nlist 1024
    FVX_FORCE_NUMPY=1 python benchmarks/run_benchmarks.py      # NumPy only, for a baseline

Writes benchmarks/results/kernels_<backend>.csv and codecs.csv and prints both tables.
Synthetic data: clustered Gaussian blobs, unit-normalised. Always confirm on your own embeddings
(validation notebook, part C) before choosing a codec.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if not os.environ.get("FVX_TEST_INSTALLED"):   # CI wheel job tests the installed wheels instead
    sys.path.insert(0, os.path.join(HERE, "..", "python"))
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

import numpy as np  # noqa: E402

import fvx_perf  # noqa: E402
from fvx_perf.bench import codec_benchmark, kernel_benchmark  # noqa: E402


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
    info = fvx_perf.backend_info()
    print("backend:", info)
    k = kernel_benchmark(a.rows, a.dim, a.nlist)
    print(k.to_string(index=False))
    k.to_csv(os.path.join(a.out, f"kernels_{info['backend']}.csv"), index=False)
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((max(10, a.codec_rows // 100), a.dim)).astype("float32")
    x = centers[rng.integers(0, len(centers), a.codec_rows)] + 0.3 * rng.standard_normal((a.codec_rows, a.dim)).astype("float32")
    c = codec_benchmark(x, truncations=[None] + [t for t in a.truncate if t < a.dim])
    print(c.to_string(index=False))
    c.to_csv(os.path.join(a.out, "codecs.csv"), index=False)


if __name__ == "__main__":
    main()
