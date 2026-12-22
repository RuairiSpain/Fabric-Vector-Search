"""Optional Rust kernels. The indexing code calls them through `kernels`, which uses the compiled package
`fabric_search_native` when it is installed and NumPy otherwise."""
from ._backend import backend_info, configure_threads, native_available

__all__ = ["backend_info", "configure_threads", "native_available"]
