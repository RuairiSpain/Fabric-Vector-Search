"""Index version metadata, stored by each store in a small state table."""
from __future__ import annotations

import json
import re
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional


def parse_iso(value) -> datetime:
    """datetime.fromisoformat for every supported Python: 3.10 accepts neither "Z" nor the seven
    fraction digits Kusto returns. Digits past microseconds are cut."""
    s = str(value).replace("Z", "+00:00")
    return datetime.fromisoformat(re.sub(r"\.(\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), s, count=1))


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _finite(v):
    """NaN and infinity become null: they are not valid JSON, so KQL parse_json and other readers reject them."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):     # NumPy scalars
        try:
            return _finite(v.item())
        except (TypeError, ValueError):
            return v
    return v


def to_json(obj) -> str:
    """Strict JSON (no NaN / Infinity); values JSON cannot hold are written as text."""
    return json.dumps(_finite(obj), default=str, allow_nan=False)


@dataclass
class IndexState:
    index_version: int
    status: str                         # building | active | retired | failed
    metric: str
    nlist: int
    nprobe: int
    dim: int
    backend: str
    built_at: str                       # ISO-8601 UTC
    rows_at_build: int
    baseline_mse: float                 # held-out quantisation error at build time
    baseline_recall: float
    watermark: str                      # Eventhouse: ingestion_time watermark; Lakehouse: source Delta version or column value
    rows_added_since_build: int = 0
    index_table: str = ""
    centroid_table: str = ""
    config_json: str = "{}"
    notes: str = ""
    activated_at: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return to_json(asdict(self))

    @classmethod
    def from_json(cls, s) -> "IndexState":
        d = json.loads(s) if isinstance(s, str) else dict(s)
        return cls(**d)

    def age_days(self, now: Optional[datetime] = None) -> float:
        now = now or utcnow()
        built = parse_iso(self.built_at)
        if built.tzinfo is None:
            built = built.replace(tzinfo=timezone.utc)
        return (now - built).total_seconds() / 86400.0
