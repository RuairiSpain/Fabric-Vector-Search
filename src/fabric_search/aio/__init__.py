"""The clients with async methods, for web apps and agents.

Network calls run on threads over the same connections as the clients in fabric_search, so they do not block
the event loop and take the same time."""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, Optional

from .._search_client import SearchClient as _SyncSearchClient
from .._search_client import SearchItemPaged
from ..indexes import IndexBuildPoller as _SyncPoller
from ..indexes import SearchIndexClient as _SyncIndexClient
from ..knowledgebases import KnowledgeBaseClient as _SyncKnowledgeBaseClient

_END = object()


async def _iterate(items) -> AsyncIterator:
    """Take each item of a sync iterator on a thread."""
    it = iter(items)
    while (item := await asyncio.to_thread(next, it, _END)) is not _END:
        yield item


class AsyncSearchItemPaged:
    """The results of a search: async for result in await client.search(...)."""

    def __init__(self, sync: SearchItemPaged):
        self._sync = sync

    async def get_count(self) -> Optional[int]:
        return await asyncio.to_thread(self._sync.get_count)

    async def get_facets(self):
        return await asyncio.to_thread(self._sync.get_facets)

    async def get_answers(self):
        return await asyncio.to_thread(self._sync.get_answers)

    async def get_debug_info(self):
        return await asyncio.to_thread(self._sync.get_debug_info)

    async def by_page(self, continuation_token: Optional[str] = None):
        async for page in _iterate(self._sync.by_page(continuation_token)):
            yield _iterate(page)

    @property
    def continuation_token(self):
        return self._sync.continuation_token

    async def __aiter__(self) -> AsyncIterator[dict]:
        async for page in _iterate(self._sync.by_page()):
            for item in page:
                yield item


class _AsyncClient:
    """The public methods of _SYNC as coroutines, and those in _ITERATORS as async iterators."""
    _SYNC: type
    _ITERATORS: tuple = ()

    def __init_subclass__(cls):
        def method(name):
            async def call(self, *args, **kwargs):
                return await asyncio.to_thread(getattr(self._sync, name), *args, **kwargs)

            async def iterate(self, *args, **kwargs):
                async for item in _iterate(await asyncio.to_thread(getattr(self._sync, name), *args, **kwargs)):
                    yield item
            f = iterate if name in cls._ITERATORS else call
            f.__name__, f.__doc__ = name, getattr(cls._SYNC, name).__doc__
            return f
        for name, member in vars(cls._SYNC).items():
            if not name.startswith("_") and callable(member) and name not in vars(cls):
                setattr(cls, name, method(name))

    def __init__(self, *args, **kwargs):
        self._sync = self._SYNC(*args, **kwargs)

    @classmethod
    def _wrap(cls, sync):
        self = cls.__new__(cls)
        self._sync = sync
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        await self.close()


class SearchClient(_AsyncClient):
    __doc__ = _SyncSearchClient.__doc__
    _SYNC = _SyncSearchClient

    @property
    def index_name(self) -> str:
        return self._sync.index_name

    async def search(self, search_text: Optional[str] = None, **kwargs) -> AsyncSearchItemPaged:
        return AsyncSearchItemPaged(await asyncio.to_thread(self._sync.search, search_text, **kwargs))

    @classmethod
    def from_documents(cls, *args, **kwargs) -> "SearchClient":
        return cls._wrap(_SyncSearchClient.from_documents(*args, **kwargs))

    @classmethod
    def from_alias(cls, *args, **kwargs) -> "SearchClient":
        return cls._wrap(_SyncSearchClient.from_alias(*args, **kwargs))


class IndexBuildPoller(_AsyncClient):
    _SYNC = _SyncPoller

    @property
    def job_id(self) -> str:
        return self._sync.job_id


class SearchIndexClient(_AsyncClient):
    __doc__ = _SyncIndexClient.__doc__
    _SYNC = _SyncIndexClient
    _ITERATORS = ("list_indexes", "list_index_names")

    @classmethod
    def from_environment(cls, *args, **kwargs) -> "SearchIndexClient":
        return cls._wrap(_SyncIndexClient.from_environment(*args, **kwargs))

    @classmethod
    def from_alias(cls, *args, **kwargs) -> "SearchIndexClient":
        return cls._wrap(_SyncIndexClient.from_alias(*args, **kwargs))

    def get_search_client(self, index_name: str, **kwargs) -> SearchClient:
        return SearchClient._wrap(self._sync.get_search_client(index_name, **kwargs))

    async def begin_build_index(self, *args, **kwargs) -> IndexBuildPoller:
        return IndexBuildPoller._wrap(await asyncio.to_thread(self._sync.begin_build_index, *args, **kwargs))


class KnowledgeBaseClient(_AsyncClient):
    __doc__ = _SyncKnowledgeBaseClient.__doc__
    _SYNC = _SyncKnowledgeBaseClient
    _ITERATORS = ("retrieve_stream",)


__all__ = ["SearchClient", "SearchIndexClient", "KnowledgeBaseClient", "AsyncSearchItemPaged", "IndexBuildPoller"]
