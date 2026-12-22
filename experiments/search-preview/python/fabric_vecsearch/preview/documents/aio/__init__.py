"""Async clients (azure.search.documents.aio names).

The network calls run on a thread pool (asyncio.to_thread) over the same keep-alive
pipeline as the sync clients, so an async web app (FastAPI, aiohttp) never blocks its
event loop and gets the same per-call latency. Native asyncio I/O is on the roadmap.
"""
from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, List, Optional

from .._search_client import SearchClient as _SyncSearchClient
from .._search_client import SearchItemPaged
from ..indexes import SearchIndexClient as _SyncIndexClient
from ..indexes import SearchIndexerClient as _SyncIndexerClient


class AsyncSearchItemPaged:
    def __init__(self, sync: SearchItemPaged):
        self._sync = sync

    async def get_count(self) -> Optional[int]:
        return await asyncio.to_thread(self._sync.get_count)

    async def get_facets(self):
        return await asyncio.to_thread(self._sync.get_facets)

    async def get_answers(self):
        return await asyncio.to_thread(self._sync.get_answers)

    async def get_coverage(self):
        return await asyncio.to_thread(self._sync.get_coverage)

    async def get_debug_info(self):
        return await asyncio.to_thread(self._sync.get_debug_info)

    def by_page(self, continuation_token: Optional[str] = None):
        gen = self._sync.by_page(continuation_token)

        async def pages():
            while True:
                page = await asyncio.to_thread(lambda: next(gen, None))
                if page is None:
                    return
                yield _AsyncList(list(page))
        return pages()

    @property
    def continuation_token(self):
        return self._sync.continuation_token

    def __aiter__(self) -> AsyncIterator[dict]:
        async def items():
            async for page in self.by_page():
                async for it in page:
                    yield it
        return items()


class _AsyncList:
    def __init__(self, items: List[dict]):
        self._items = items

    def __aiter__(self):
        async def gen():
            for i in self._items:
                yield i
        return gen()


def _wrap_async(cls):
    """Copy the public methods of a sync client as coroutines."""
    def make(name):
        async def method(self, *a, **k):
            return await asyncio.to_thread(getattr(self._sync, name), *a, **k)
        method.__name__ = name
        return method
    for name in dir(cls.SYNC):
        if not name.startswith("_") and callable(getattr(cls.SYNC, name)) and name not in cls.__dict__:
            setattr(cls, name, make(name))
    return cls


@_wrap_async
class SearchClient:
    SYNC = _SyncSearchClient

    def __init__(self, endpoint: str, index_name: str, credential, **kwargs):
        self._sync = _SyncSearchClient(endpoint, index_name, credential, **kwargs)

    async def search(self, search_text: Optional[str] = None, **kwargs) -> AsyncSearchItemPaged:
        return AsyncSearchItemPaged(await asyncio.to_thread(self._sync.search, search_text, **kwargs))

    async def close(self):
        await asyncio.to_thread(self._sync.close)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        await self.close()


@_wrap_async
class SearchIndexClient:
    SYNC = _SyncIndexClient

    def __init__(self, endpoint: str, credential, **kwargs):
        self._sync = _SyncIndexClient(endpoint, credential, **kwargs)

    async def list_indexes(self, **kw):
        for i in await asyncio.to_thread(lambda: list(self._sync.list_indexes(**kw))):
            yield i

    async def list_index_names(self, **kw):
        for i in await asyncio.to_thread(lambda: list(self._sync.list_index_names(**kw))):
            yield i

    def get_search_client(self, index_name: str, **kwargs) -> SearchClient:
        """Wrap the sync child so it inherits this client's captured operator profile."""
        c = SearchClient.__new__(SearchClient)
        c._sync = self._sync.get_search_client(index_name, **kwargs)
        return c

    async def close(self):
        await asyncio.to_thread(self._sync.close)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        await self.close()


@_wrap_async
class SearchIndexerClient:
    SYNC = _SyncIndexerClient

    def __init__(self, endpoint: str, credential, **kwargs):
        self._sync = _SyncIndexerClient(endpoint, credential, **kwargs)

    async def close(self):
        await asyncio.to_thread(self._sync.close)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        await self.close()


__all__ = ["SearchClient", "SearchIndexClient", "SearchIndexerClient", "AsyncSearchItemPaged"]
