"""PerfConfig: the settings this experiment adds on top of fabric_search._indexing.IndexConfig.

They mirror Azure AI Search vector compression settings:

| fabric_search._native              | Azure AI Search equivalent                          |
|-----------------------|-----------------------------------------------------|
| vector_codec          | narrow types (Edm.Half / SByte) + scalar / binary quantization |
| keep_original         | "preserveOriginals" vs "discardOriginals" rescore storage |
| oversampling          | rescoringOptions.defaultOversampling                 |
| truncate_dimension    | truncationDimension (Matryoshka / MRL models only)   |
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from ..codecs import CODECS

DEFAULT_OVERSAMPLING = {"float32": 1.0, "bfloat16": 1.0, "float16": 1.0, "int8": 4.0, "binary": 10.0}
DEFAULT_KEEP_ORIGINAL = {"float32": "none", "bfloat16": "none", "float16": "none",
                         "int8": "bfloat16", "binary": "bfloat16"}


@dataclass
class PerfConfig:
    vector_codec: str = "bfloat16"          # float32 | bfloat16 | float16 | int8 | binary
    keep_original: Optional[str] = None     # none | bfloat16 | float16 | float32 (None = codec default)
    oversampling: Optional[float] = None    # candidates = k * oversampling before rescoring (None = codec default)
    truncate_dimension: Optional[int] = None  # MRL models only; re-normalised after truncation
    batch_rows: int = 100_000               # rows per Arrow batch read from the source table
    sort_buckets: int = 64                  # write layout: rows grouped into this many cluster_id ranges
    memory_budget_bytes: int = 4 * 1024 ** 3  # above this the sorted write spills to local disk
    spill_dir: Optional[str] = None         # default: a temp folder on the notebook's local disk
    codec_calibration_rows: int = 100_000   # int8 percentiles / binary means are fitted on this many rows
    state_cache_seconds: float = 5.0        # search() re-reads the state table at most this often
    threads: Optional[int] = None           # Rust thread pool size (None = all vCores)

    def __post_init__(self):
        if self.vector_codec not in CODECS:
            raise ValueError(f"vector_codec must be one of {CODECS}")
        if self.keep_original is None:
            self.keep_original = DEFAULT_KEEP_ORIGINAL[self.vector_codec]
        if self.keep_original not in ("none", "bfloat16", "float16", "float32"):
            raise ValueError("keep_original must be none | bfloat16 | float16 | float32")
        if self.vector_codec == "binary" and self.keep_original == "none":
            raise ValueError("binary codes are too coarse to rank alone: keep_original must not be 'none'")
        if self.oversampling is None:
            self.oversampling = DEFAULT_OVERSAMPLING[self.vector_codec] if self.keep_original != "none" else 1.0
        if self.oversampling < 1:
            raise ValueError("oversampling must be >= 1")
        if self.truncate_dimension is not None and self.truncate_dimension < 8:
            raise ValueError("truncate_dimension must be >= 8")
        if self.sort_buckets < 1 or self.batch_rows < 1:
            raise ValueError("sort_buckets and batch_rows must be >= 1")

    @property
    def rescore(self) -> bool:
        return self.keep_original != "none"

    def as_dict(self) -> dict:
        return asdict(self)
