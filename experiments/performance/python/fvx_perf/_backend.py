"""Pick the compiled Rust module when it is importable, else the NumPy reference.

Set the environment variable FVX_FORCE_NUMPY=1 to force the NumPy path (A/B tests,
or to rule the native module out while troubleshooting).
"""
from __future__ import annotations

import os

NATIVE = None
NATIVE_ERROR = None

if os.environ.get("FVX_FORCE_NUMPY", "").strip() not in ("1", "true", "yes"):
    import importlib.util as _ilu
    if _ilu.find_spec(__name__.rsplit(".", 1)[0] + "._native") is None:
        NATIVE_ERROR = "compiled module not installed (pure-Python install): using NumPy"
    else:
        try:  # pragma: no cover - depends on the build
            from . import _native as NATIVE  # type: ignore
        except Exception as e:  # a wheel built for another CPU / glibc / Python
            NATIVE, NATIVE_ERROR = None, repr(e)
else:
    NATIVE_ERROR = "disabled by FVX_FORCE_NUMPY"


def native_available() -> bool:
    return NATIVE is not None


def backend_info() -> dict:
    """What is running: shown by the setup notebook and logged with every build."""
    info = {"backend": "rust" if NATIVE else "numpy", "native_error": NATIVE_ERROR}
    if NATIVE:
        info.update(native_version=NATIVE.__version__, threads=NATIVE.num_threads(),
                    cpu_features=list(NATIVE.cpu_features()))
    else:
        info.update(threads=os.cpu_count())
    return info


def configure_threads(n: int) -> bool:
    """Size the Rust thread pool (call before the first kernel). No-op for NumPy."""
    return bool(NATIVE.configure_threads(int(n))) if NATIVE else False
