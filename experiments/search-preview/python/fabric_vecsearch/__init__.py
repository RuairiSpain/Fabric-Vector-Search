"""fabric_vecsearch: search features layered on top of fabric_vecindex.

Everything public lives under ``fabric_vecsearch.preview``. The ``preview``
segment is deliberate: the API is experimental, may change between releases
and is not covered by the root package's compatibility promise.

    from fabric_vecsearch.preview import SearchClient, SearchRequest, VectorQuery
"""
__version__ = "0.9.0a1"
