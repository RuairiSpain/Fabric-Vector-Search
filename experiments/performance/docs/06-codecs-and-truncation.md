# 06 · Codecs, rescoring and truncation

These settings mirror Azure AI Search vector compression: narrow types, scalar (int8) and binary quantization,
rescoring with oversampling, and Matryoshka truncation. Centroids are never compressed.

## Settings (`PerfConfig`)

| Setting | Values | Default | Notes |
|---|---|---|---|
| `vector_codec` | `float32`, `bfloat16`, `float16`, `int8`, `binary` | `bfloat16` | how index rows are stored and scanned |
| `keep_original` | `none`, `bfloat16`, `float16`, `float32` | `none` for float codecs, `bfloat16` for int8 / binary | extra copy used only to re-rank candidates |
| `oversampling` | ≥ 1 | 1 (float codecs), **4 (int8)**, 10 (binary) | candidates = k × oversampling before re-ranking |
| `truncate_dimension` | int ≥ 8 or None | None | keep the first N components, then re-normalise |

Rules enforced: `binary` needs `keep_original` ≠ none; `int8` / `binary` are cosine-only; centroids stay float32;
`float32` keeps a Spark-readable `embedding array<float>` column, the others a `code binary` column.

## How each codec works

| Codec | Bytes (d = 1536) | Encode | Scan score |
|---|---|---|---|
| float32 | 6 144 | as is | q·x |
| bfloat16 | 3 072 | top 16 bits, round to nearest even | q·x̂ |
| float16 | 3 072 | IEEE half, round to nearest even | q·x̂ |
| int8 | 1 536 | per dimension `round((x−mid)/scale)` clipped to ±127; mid/scale from the 0.5–99.5 percentiles of a sample | q·mid + Σ (q·scale)ⱼ cⱼ (no decode) |
| binary | 192 | bit j = xⱼ > meanⱼ (mean-centred signs) | d − 2·hamming |

## Memory and storage per 10 M vectors, d = 1536

| Layout | Scan data | + rescore copy (bf16) |
|---|---|---|
| float32 | 61.4 GB | — |
| bfloat16 | 30.7 GB | — |
| int8 | 15.4 GB | 46.1 GB total on disk; in-memory search can load codes only (`load_rescore=False`) at lower recall |
| binary | 1.9 GB | 32.6 GB total on disk |
| truncate 512 + int8 | 5.1 GB | 15.4 GB total |

On disk, the Delta search only reads the `rescore` column for the probed lists, and Parquet reads columns
independently, so the scan cost follows the "scan data" column.

## Measured recall (synthetic, authoring environment, NumPy path)

Clustered Gaussian blobs, 10 000 vectors, d = 256, 200 queries, recall@10 against float32 exact search, full scan
(no IVF, so this is codec loss only). `benchmarks/run_benchmarks.py --codec-rows 10000 --dim 256 --truncate 128`:

| Codec | Rescore | Oversampling | Recall@10 | Scan bytes / vector |
|---|---|---|---|---|
| float32 | – | 1 | 1.000 | 1 024 |
| bfloat16 | – | 1 | 0.983 | 512 |
| float16 | – | 1 | 0.998 | 512 |
| int8 | no | 1 | 0.723 | 256 |
| int8 | bf16 copy | 4 | 0.971 | 256 |
| binary | no | 1 | 0.280 | 32 |
| binary | bf16 copy | 10 | 0.977 | 32 |
| any codec, truncated to 128 | | | ≈ 0.50 | — (these vectors are **not** MRL-trained) |

What this shows:
* bfloat16 and float16 are near-lossless at half the size; **float16 was more accurate than bfloat16** for unit
  vectors (more mantissa bits, and unit vectors never need bf16's range). Consider float16 as the default once
  confirmed on real embeddings.
* int8 alone loses ranking detail on tightly clustered data; with re-ranking at 4× oversampling it recovers. At 2× it
  reached only 0.93 in a similar test, which is why the default is 4. Re-ranking with a bf16 copy caps recall at the bf16 level;
  use `keep_original="float32"` for exact re-ranking.
* Binary alone is unusable here but re-ranks well at 10×; an earlier test on unstructured 1536-d random data
  reached only 0.30 even with re-ranking. **Binary depends on the data**: always validate.
* Truncation on a model that was not trained for it halves recall. Only use it with MRL models
  (e.g. OpenAI text-embedding-3-*), and measure.

Run notebook 05 part C on your own embeddings before changing these settings. Real embedding distributions differ
from synthetic blobs.

## Choosing

| Goal | Setting |
|---|---|
| Safest, half the storage | `bfloat16` (default) or `float16` |
| 4× smaller, near-full recall | `int8` + `keep_original="bfloat16"`, oversampling 4 |
| Largest in-memory index per GB | `binary` + rescore, oversampling 10–20, only if part C passes |
| MRL model, cut further | `truncate_dimension` 512 or 1024 + `int8`, validate |
| Other Spark jobs read the index | `float32` |
