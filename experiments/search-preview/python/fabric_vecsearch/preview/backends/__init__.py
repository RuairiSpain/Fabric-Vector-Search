"""Retrieval backends. MemoryBackend needs only NumPy/pandas; the Lakehouse (Spark)
and Eventhouse (KQL) backends are imported lazily so this package loads anywhere."""
from .base import SearchBackend
from .memory import MemoryBackend


def __getattr__(name):
    if name in ("LakehouseSearchBackend", "KeywordIndex"):
        from . import lakehouse
        return getattr(lakehouse, name)
    if name == "EventhouseSearchBackend":
        from .eventhouse import EventhouseSearchBackend
        return EventhouseSearchBackend
    raise AttributeError(name)


__all__ = ["SearchBackend", "MemoryBackend", "LakehouseSearchBackend", "KeywordIndex", "EventhouseSearchBackend"]
