"""ISO-8601 parsing that behaves the same on every supported Python (standard library only)."""
from __future__ import annotations

import re
from datetime import datetime


def parse_iso(value: str) -> datetime:
    """datetime.fromisoformat for Python 3.10 too, which accepts neither "Z", "+0100", nor a fraction
    that is not 3 or 6 digits long. Digits past microseconds are cut."""
    s = value.replace("Z", "+00:00")
    s = re.sub(r"(:\d\d(?:\.\d+)?[+-]\d\d)(\d\d)$", r"\1:\2", s)
    return datetime.fromisoformat(re.sub(r"\.(\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), s, count=1))
