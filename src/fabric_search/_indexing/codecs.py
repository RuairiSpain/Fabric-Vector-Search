"""Vector codecs: how index rows are stored and scanned.

All codecs store a row as a fixed-width byte string (`uint8` matrix n x bytes_per_vector),
which maps to a Delta `binary` column. float32 is the exception in the Lakehouse store:
it is written as `array<float>` so Spark, the SQL endpoint and the root package can read it.

| codec    | bytes for d=1536 | vs float32 | scan score                              | notes |
|----------|------------------|-----------:|-----------------------------------------|-------|
| float32  | 6144             | 1x         | exact inner product                     | Spark-readable column |
| bfloat16 | 3072             | 2x smaller | inner product, ~3 significant digits    | default; recall ~= float32 |
| float16  | 3072             | 2x smaller | inner product, ~3.3 significant digits  | fine for unit vectors |
| int8     | 1536             | 4x smaller | q.mid + (q*scale).code                  | rescore recommended |
| binary   | 192              | 32x smaller| d - 2*hamming                           | needs rescore; validate first |

int8 calibration: per dimension, the 0.5th-99.5th percentile range of a sample is mapped
to [-127, 127] (outliers clip). Binary: bit j = x_j > mean_j (mean-centred signs, so
embeddings that are not zero-centred still use every bit).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .._native import kernels as K

CODECS = ("float32", "bfloat16", "float16", "int8", "binary")
LOSSY_NEEDS_RESCORE = ("int8", "binary")


def bytes_per_vector(name: str, dim: int) -> int:
    return {"float32": 4 * dim, "bfloat16": 2 * dim, "float16": 2 * dim, "int8": dim,
            "binary": (dim + 7) // 8}[name]


@dataclass
class Codec:
    name: str
    dim: int
    params: dict = field(default_factory=dict)   # int8: mid, scale; binary: mean (np.float32 arrays)

    def __post_init__(self):
        if self.name not in CODECS:
            raise ValueError(f"vector_codec must be one of {CODECS}, got {self.name!r}")
        if type(self.dim) is not int or self.dim < 1:
            raise ValueError("codec dimension must be a positive integer")
        self.params = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in self.params.items()}
        expected = {"int8": {"mid", "scale"}, "binary": {"mean"}}.get(self.name, set())
        if set(self.params) != expected or any(v.shape != (self.dim,) or not np.isfinite(v).all()
                                               for v in self.params.values()):
            raise ValueError("codec parameters do not match the codec or dimension")
        if self.name == "int8" and (self.params["scale"] < 0).any():
            raise ValueError("int8 scale cannot be negative")

    # ------------------------------------------------------------------ calibration
    @classmethod
    def calibrate(cls, name: str, sample: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.5) -> "Codec":
        """Fit codec parameters on a sample of PREPARED (normalised / truncated) vectors."""
        sample = np.asarray(sample, dtype=np.float32)
        if sample.ndim != 2 or not np.isfinite(sample).all() or not 0 <= low_pct <= high_pct <= 100:
            raise ValueError("calibration requires finite vector rows and ordered percentiles")
        d = sample.shape[1]
        if name == "int8":
            if len(sample) == 0:
                raise ValueError("int8 calibration needs a non-empty sample")
            lo, hi = np.percentile(sample, [low_pct, high_pct], axis=0).astype(np.float32)
            return cls(name, d, {"mid": (hi + lo) / 2, "scale": (hi - lo) / 254.0})
        if name == "binary":
            mean = sample.mean(axis=0) if len(sample) else np.zeros(d, np.float32)
            return cls(name, d, {"mean": mean})
        return cls(name, d)

    @property
    def bytes_per_vector(self) -> int:
        return bytes_per_vector(self.name, self.dim)

    # ------------------------------------------------------------------ encode / decode
    def encode(self, x: np.ndarray) -> np.ndarray:
        """(n, dim) float32 -> (n, bytes_per_vector) uint8, C-contiguous."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}) vectors, got {x.shape}")
        if self.name == "float32":
            c = x
        elif self.name == "bfloat16":
            c = K.encode_bf16(x)
        elif self.name == "float16":
            c = K.encode_f16(x)
        elif self.name == "int8":
            c = K.encode_int8(x, self.params["mid"], self.params["scale"])
        else:
            c = K.encode_binary(x, self.params["mean"])
        return np.ascontiguousarray(c).view(np.uint8).reshape(len(x), self.bytes_per_vector)

    def view(self, codes: np.ndarray) -> np.ndarray:
        """uint8 byte matrix -> the typed matrix the kernels take (no copy)."""
        codes = np.asarray(codes)
        if codes.dtype != np.uint8 or codes.ndim != 2 or codes.shape[1] != self.bytes_per_vector:
            raise ValueError(f"expected a uint8 code matrix with {self.bytes_per_vector} bytes per row")
        codes = np.ascontiguousarray(codes)
        return {"float32": lambda c: c.view(np.float32), "bfloat16": lambda c: c.view(np.uint16),
                "float16": lambda c: c.view(np.uint16), "int8": lambda c: c.view(np.int8),
                "binary": lambda c: c}[self.name](codes)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Approximate float32 vectors. Binary decodes to unit sign vectors (+-1/sqrt(d))."""
        v = self.view(codes)
        if self.name == "float32":
            return np.array(v, dtype=np.float32)
        if self.name == "bfloat16":
            return K.decode_bf16(v)
        if self.name == "float16":
            return K.decode_f16(v)
        if self.name == "int8":
            return K.decode_int8(v, self.params["mid"], self.params["scale"])
        bits = np.unpackbits(v, axis=1, count=self.dim, bitorder="big").astype(np.float32)
        return (bits * 2 - 1) / np.float32(np.sqrt(self.dim))

    # ------------------------------------------------------------------ scoring
    def prepare_query(self, q: np.ndarray):
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query has {q.shape[0]} dims, index has {self.dim}")
        if self.name == "binary":
            return self.encode(q[None, :])[0]
        return q

    def score(self, q_prepared, codes: np.ndarray, ranges=None) -> np.ndarray:
        """Higher is closer. `ranges` = [(start, end), ...] rows to scan (IVF lists)."""
        v = self.view(codes)
        if self.name == "float32":
            return K.score_f32(q_prepared, v, ranges)
        if self.name in ("bfloat16", "float16"):
            return K.score_half(q_prepared, v, self.name, ranges)
        if self.name == "int8":
            return K.score_int8(q_prepared, v, self.params["mid"], self.params["scale"], ranges)
        return K.score_binary(q_prepared, v, self.dim, ranges)

    # ------------------------------------------------------------------ persistence
    def to_json(self) -> str:
        return json.dumps({"name": self.name, "dim": self.dim,
                           "params": {k: v.tolist() for k, v in self.params.items()}})

    @classmethod
    def from_json(cls, s: str) -> "Codec":
        d = json.loads(s)
        return cls(d["name"], d["dim"], {k: np.asarray(v, np.float32) for k, v in d["params"].items()})


def rescore_codec(name: Optional[str], dim: int) -> Optional[Codec]:
    """The full-precision copy kept for rescoring ('none' -> None)."""
    if name in (None, "none"):
        return None
    if name not in ("bfloat16", "float16", "float32"):
        raise ValueError("keep_original must be none | bfloat16 | float16 | float32")
    return Codec(name, dim)
