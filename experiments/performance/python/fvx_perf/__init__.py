"""fvx_perf - experimental performance layer for fabric_vecindex.

    import fvx_perf
    fvx_perf.backend_info()     # {'backend': 'rust' | 'numpy', ...}
    fvx_perf.accelerate()       # use Rust kernels inside fabric_vecindex (any store)

    from fvx_perf import FastLakehouseStore, PerfConfig, tables_uri
    store = FastLakehouseStore(tables_uri("<workspace-id>", "<lakehouse-id>"), "docs",
                               writer_coordinator=coordinate_writer,  # external single writer; see doc 05
                               perf=PerfConfig(vector_codec="int8"))

Everything works without the compiled module (NumPy reference), only slower.
"""
from ._backend import backend_info, configure_threads, native_available
from .accelerate import accelerate, deaccelerate, is_accelerated
from .codecs import CODECS, Codec
from .config import PerfConfig
from .memsearch import MemoryIVF
from .onelake import fabric_storage_options, tables_uri
from .store import FastLakehouseStore
from .tableio import DeltaRsIO, MemoryIO, TableIO

__version__ = "0.1.0"
__all__ = ["backend_info", "configure_threads", "native_available", "accelerate", "deaccelerate",
           "is_accelerated", "CODECS", "Codec", "PerfConfig", "MemoryIVF", "fabric_storage_options",
           "tables_uri", "FastLakehouseStore", "DeltaRsIO", "MemoryIO", "TableIO"]
