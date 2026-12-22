"""fabric_search._native - experimental performance layer for fabric_search._indexing.

    import fabric_search._native
    fabric_search._native.backend_info()     # {'backend': 'rust' | 'numpy', ...}
    fabric_search._native.accelerate()       # use Rust kernels inside fabric_search._indexing (any store)

    from fabric_search._native import FastLakehouseStore, PerfConfig, tables_uri
    store = FastLakehouseStore(tables_uri("<workspace-id>", "<lakehouse-id>"), "docs",
                               writer_coordinator=coordinate_writer,  # external single writer; see doc 05
                               perf=PerfConfig(vector_codec="int8"))

Everything works without the compiled module (NumPy reference), only slower.
"""
import importlib as _importlib

from ._backend import backend_info, configure_threads, native_available
from .accelerate import accelerate, deaccelerate, is_accelerated

# The stores and codecs import the kernels from this package, so they load on first use.
_EXPORTS = {"CODECS": "codecs", "Codec": "codecs", "PerfConfig": "stores.delta_config", "MemoryIVF": "memory_ivf",
            "fabric_storage_options": "stores.onelake", "tables_uri": "stores.onelake",
            "FastLakehouseStore": "stores.delta_lakehouse", "DeltaRsIO": "stores.tableio",
            "MemoryIO": "stores.tableio", "TableIO": "stores.tableio"}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(_importlib.import_module("fabric_search._indexing." + _EXPORTS[name]), name)


__all__ = ["backend_info", "configure_threads", "native_available", "accelerate", "deaccelerate",
           "is_accelerated", *_EXPORTS]
