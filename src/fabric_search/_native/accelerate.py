"""Swap the hot NumPy kernels of fabric_search._indexing for the Rust ones, in place.

    import fabric_search._native
    fabric_search._native.accelerate()          # every later fabric_search._indexing call uses Rust kernels
    fabric_search._native.deaccelerate()        # back to the original NumPy code

This helps any store (Lakehouse via Spark, Eventhouse, or the delta-rs store here) because
training (e-means passes), nprobe tuning and health checks all call these functions.
Without the compiled module accelerate() is a no-op unless force=True (NumPy reference).
"""
from __future__ import annotations

import sys
from typing import Iterable, Optional

from . import kernels as K
from ._backend import NATIVE

_ORIGINALS: dict = {}
KERNELS = ("assign", "cluster_sums", "l2_normalize")
_MODULES = ("trainer", "ivf", "health", "manager", "validation", "vectors")


def _targets(name: str):
    for mod in _MODULES:
        m = sys.modules.get(f"fabric_search._indexing.{mod}")
        if m is not None and hasattr(m, {"cluster_sums": "_cluster_sums"}.get(name, name)):
            yield m


def accelerate(kernels: Optional[Iterable[str]] = None, force: bool = False) -> dict:
    """Patch the given kernels (default all). Returns {kernel: [patched modules]}."""
    import fabric_search._indexing.trainer  # noqa: F401  (make sure the modules are loaded)
    import fabric_search._indexing.ivf  # noqa: F401
    import fabric_search._indexing.health  # noqa: F401
    import fabric_search._indexing.manager  # noqa: F401
    import fabric_search._indexing.validation  # noqa: F401
    import fabric_search._indexing.vectors  # noqa: F401
    if NATIVE is None and not force:
        return {}
    repl = {"assign": K.assign, "cluster_sums": K.cluster_sums, "l2_normalize": K.l2_normalize}
    done = {}
    for name in (kernels or KERNELS):
        if name not in repl:
            raise ValueError(f"unknown kernel {name!r}; choose from {KERNELS}")
        attr = "_cluster_sums" if name == "cluster_sums" else name
        for m in _targets(name):
            key = (m.__name__, attr)
            if key not in _ORIGINALS:
                _ORIGINALS[key] = getattr(m, attr)
            setattr(m, attr, repl[name])
            done.setdefault(name, []).append(m.__name__)
    return done


def deaccelerate() -> None:
    for (mod, attr), fn in list(_ORIGINALS.items()):
        setattr(sys.modules[mod], attr, fn)
    _ORIGINALS.clear()


def is_accelerated() -> bool:
    return bool(_ORIGINALS)
