"""Vector compression (tier 2): scalar (int8) and binary quantization, Matryoshka truncation,
oversampling and full-precision rescoring - the AI Search compression options.

Storage (written by the SDK at upload, hidden from results):
    fvs_q_<field>   int8 codes (dynamic array of ints, absmax-scaled per vector)   scalar
                    or sign bits packed into 64-bit longs (dynamic array of longs)  binary
    fvs_qs_<field>  the per-vector scale (real), scalar only
Absmax scaling per vector keeps cosine and dot-product ranking without a calibration pass.

Search: candidates are scored on the codes (series_cosine_similarity over int8, or Hamming
distance with bitset_count_ones(binary_xor()) over the packed longs), restricted to the probed
IVF lists when an e-means index exists; the top k x oversampling are then rescored with the
original vectors (rescoring on), or returned as they are (discardOriginals).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .ai import l2_normalize


@dataclass
class CompressionSpec:
    kind: str                       # scalar | binary
    truncate: Optional[int]
    rescore: bool
    oversampling: float
    discard_originals: bool


def spec_for(comp) -> Optional[CompressionSpec]:
    if comp is None:
        return None
    if comp.kind not in ("scalarQuantization", "binaryQuantization"):
        raise ValueError(f"unsupported compression kind {comp.kind!r}")
    kind = "binary" if comp.kind == "binaryQuantization" else "scalar"
    ro = comp.rescoring_options
    rescore = True if ro is None or ro.enable_rescoring is None else bool(ro.enable_rescoring)
    from .plan import oversampling_factor
    os_ = ro.default_oversampling if ro is not None else None
    if os_ is None:
        os_ = comp.default_oversampling
    os_ = oversampling_factor(4.0 if os_ is None else os_)
    method = getattr(getattr(ro, "rescore_storage_method", None), "value", getattr(ro, "rescore_storage_method", None))
    discard = method == "discardOriginals"
    if discard:
        rescore = False
    if kind == "scalar":
        dt = getattr(getattr(comp.parameters, "quantized_data_type", None), "value",
                     getattr(comp.parameters, "quantized_data_type", None)) if comp.parameters else None
        if dt not in (None, "int8"):
            raise ValueError("scalar quantization supports quantized_data_type='int8'")
    return CompressionSpec(kind, int(comp.truncation_dimension) if comp.truncation_dimension else None, rescore,
                           max(1.0, os_), discard)


def code_column(field: str) -> str:
    return f"fvs_q_{field}"


def scale_column(field: str) -> str:
    return f"fvs_qs_{field}"


def prepare(vec: Sequence[float], spec: CompressionSpec, metric: str) -> List[float]:
    v = [float(x) for x in vec]
    if spec.truncate:
        v = v[:spec.truncate]
        if metric == "cosine":
            v = l2_normalize(v)
    return v


def quantize_int8(vec: Sequence[float]) -> Tuple[List[int], float]:
    m = max((abs(x) for x in vec), default=0.0)
    if m == 0:
        return [0] * len(vec), 0.0
    return [int(round((x / m) * 127.0)) for x in vec], m / 127.0


def pack_bits(vec: Sequence[float]) -> List[int]:
    out = []
    for i in range(0, len(vec), 64):
        word = 0
        for j, x in enumerate(vec[i:i + 64]):
            if x > 0:
                word |= 1 << j
        if word >= 1 << 63:
            word -= 1 << 64                     # signed int64, as stored in KQL long
        out.append(word)
    return out


def encode(vec: Sequence[float], spec: CompressionSpec, metric: str):
    v = prepare(vec, spec, metric)
    if spec.kind == "binary":
        return pack_bits(v), None
    return quantize_int8(v)


def popcount(x: int) -> int:
    return bin(x & 0xFFFFFFFFFFFFFFFF).count("1")


def score_codes(q_codes, q_scale, d_codes, d_scale, spec: CompressionSpec, metric: str, dims: int) -> float:
    """Python equivalent of the KQL candidate score (LocalEngine, tests)."""
    if spec.kind == "binary":
        ham = sum(popcount(a ^ b) for a, b in zip(q_codes, d_codes))
        return 1.0 - ham / float(dims)
    dot = sum(a * b for a, b in zip(q_codes, d_codes))
    if metric == "cosine":
        na = math.sqrt(sum(a * a for a in q_codes)) or 1.0
        nb = math.sqrt(sum(b * b for b in d_codes)) or 1.0
        return dot / (na * nb)
    return dot * (q_scale or 0.0) * (d_scale or 0.0)


def kql_score(spec: CompressionSpec, metric: str, field: str, param: str, q_codes: List[int], dims: int) -> str:
    from .._engines.kql import q
    col = q(code_column(field))
    if spec.kind == "binary":
        terms = " + ".join(f"bitset_count_ones(binary_xor(tolong({col}[{i}]), long({int(c)})))" for i, c in enumerate(q_codes))
        return f"(1.0 - todouble({terms}) / {float(dims)!r})"
    if metric == "cosine":
        return f"series_cosine_similarity({param}, todynamic({col}))"
    return f"(series_dot_product({param}, todynamic({col})) * toreal({q(scale_column(field))}) * {param}_s)"
