"""Generates the preview Fabric notebooks in ../notebooks (nbformat 4, import into a Fabric workspace).
Edit this file, then run:  python tools/build_notebooks.py"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks", "search")


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s, tags=None):
    c = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
    if tags: c["metadata"]["tags"] = tags
    return c
def nb(cells):
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"name": "synapse_pyspark", "display_name": "Synapse PySpark"},
                         "language_info": {"name": "python"}}}


INSTALL = [md("""
### Install (preview)
Recommended: add `fabric_vecindex-0.2.1-py3-none-any.whl` **and** `fabric_vecsearch_preview-0.1.0a1-py3-none-any.whl`
to a Fabric Environment and attach it (installs on the driver and executors). Quick trial: run the cell below.
For the embedding and reranking examples, set `FABRIC_VECSEARCH_ENABLE_PREVIEW=1` in trusted
notebook startup before the client is created. Restart/recreate after changing this setting.
"""), code("""
# %pip install /lakehouse/default/Files/wheels/fabric_vecindex-0.2.1-py3-none-any.whl /lakehouse/default/Files/wheels/fabric_vecsearch_preview-0.1.0a1-py3-none-any.whl azure-kusto-data
""")]

PARAMS = code('''
# ---------------- parameters ----------------
STORE = "lakehouse"                  # "lakehouse" or "eventhouse"
SOURCE_TABLE = "docs"                # the table already indexed by fabric_search._indexing (never modified)
ID_COLUMN = "id"
VECTOR_COLUMN = "embedding"
TEXT_FIELDS = ["title", "content"]   # searchable (BM25) columns
CONTENT_FIELD = "content"            # what the reranker reads
FILTERABLE_FIELDS = {"category": "string", "year": "int", "region": "string", "published_at": "datetime"}
RETRIEVABLE_FIELDS = None            # None = any column may be selected; or a list
PROFILE_PATH = f"/lakehouse/default/Files/vecsearch/{SOURCE_TABLE}.profile.json"

# Embedding model that produced VECTOR_COLUMN (used to embed query text)
AOAI_ENDPOINT = "https://<resource>.openai.azure.com"
EMBED_DEPLOYMENT = "text-embedding-3-large"
EMBED_DIMENSIONS = 1024              # must equal the index dimension

# Optional reranker (LLM 0-4 scores) - leave empty to skip
RERANK_DEPLOYMENT = ""               # e.g. "gpt-4o-mini"

# Eventhouse only
KUSTO_URI = "https://<eventhouse-query-uri>.kusto.fabric.microsoft.com"
KUSTO_DATABASE = "<kql-database>"
# Lakehouse only
CHANGE_MODE = "cdf"
CHANGE_COLUMN = None
''', tags=["parameters"])

TRUST = code('''
# Operator configuration: edit in the notebook, not in pipeline parameters.
TRUSTED_KUSTO_HOSTS = ("<eventhouse-query-host>.kusto.fabric.microsoft.com",)
ALLOW_GENERIC_KUSTO_AUDIENCE = False
''')

OPEN = code('''
import warnings
from fabric_search._indexing.stores.spark_lakehouse import LakehouseStore
from fabric_search._indexing.stores.eventhouse import EventhouseStore
from fabric_search._notebook import (SearchClient, SearchProfile, SearchRequest, VectorQuery, field,
                                      AzureOpenAIVectorizer, AzureOpenAIChatReranker, fabric_token_provider)
from fabric_search._notebook.backends import LakehouseSearchBackend, EventhouseSearchBackend, KeywordIndex

if STORE == "lakehouse":
    store = LakehouseStore(spark, SOURCE_TABLE, ID_COLUMN, VECTOR_COLUMN, change_mode=CHANGE_MODE, change_column=CHANGE_COLUMN)
    backend = LakehouseSearchBackend(spark, store, text_fields=TEXT_FIELDS)
else:
    store = EventhouseStore(spark, KUSTO_URI, KUSTO_DATABASE, SOURCE_TABLE, ID_COLUMN, VECTOR_COLUMN,
                            trusted_hosts=TRUSTED_KUSTO_HOSTS, allow_generic_kusto_audience=ALLOW_GENERIC_KUSTO_AUDIENCE)
    backend = EventhouseSearchBackend(store, text_fields=TEXT_FIELDS)

profile = SearchProfile.load(PROFILE_PATH)
token = fabric_token_provider()          # notebook identity: no keys in code
vectorizer = AzureOpenAIVectorizer(AOAI_ENDPOINT, EMBED_DEPLOYMENT, EMBED_DIMENSIONS, token_provider=token)
reranker = AzureOpenAIChatReranker(AOAI_ENDPOINT, RERANK_DEPLOYMENT, token_provider=token) if RERANK_DEPLOYMENT else None
client = SearchClient(backend, profile, vectorizer=vectorizer, reranker=reranker)
print(backend.index_info())
''')

NB = {}

NB["01_profile_and_keyword_index"] = nb([md("""
# 01 · Search profile and keyword index (preview)
Creates the **search profile** (searchable / filterable / retrievable columns, embedding model, filter thresholds)
and, for a Lakehouse, builds the **BM25 keyword index** used by hybrid search.
Run once after `fabric_search._indexing` has built the vector index; re-run when the profile changes.
Eventhouse needs no keyword index: KQL's term index is used directly.
"""), *INSTALL, PARAMS, TRUST, code('''
from fabric_search._indexing.stores.spark_lakehouse import LakehouseStore
from fabric_search._indexing.stores.eventhouse import EventhouseStore
from fabric_search._notebook import SearchProfile, FilterTuning, VectorizerSpec
from fabric_search._notebook.backends import KeywordIndex

store = (LakehouseStore(spark, SOURCE_TABLE, ID_COLUMN, VECTOR_COLUMN, change_mode=CHANGE_MODE, change_column=CHANGE_COLUMN)
         if STORE == "lakehouse" else EventhouseStore(spark, KUSTO_URI, KUSTO_DATABASE, SOURCE_TABLE, ID_COLUMN, VECTOR_COLUMN,
                                                        trusted_hosts=TRUSTED_KUSTO_HOSTS,
                                                        allow_generic_kusto_audience=ALLOW_GENERIC_KUSTO_AUDIENCE))
st = store.read_state()
assert st is not None, "build the vector index first (root notebook 01_full_index)"
assert st.dim == EMBED_DIMENSIONS, f"index is {st.dim}-d but EMBED_DIMENSIONS={EMBED_DIMENSIONS}"
'''), md("""
## Admin settings
`FilterTuning` controls how filtered vector queries are planned (see docs/03-filters.md):
* `exact_max_rows` / `min_selectivity`: small or very selective filters are scanned exactly (recall 1.0).
* `max_nprobe_boost`: cap on how far nprobe is widened for selective filters.
* `post_filter_overfetch`: candidates retrieved before a postFilter.
"""), code('''
profile = SearchProfile(
    name=SOURCE_TABLE,
    text_fields=TEXT_FIELDS,
    content_field=CONTENT_FIELD,
    filterable_fields=FILTERABLE_FIELDS,
    retrievable_fields=RETRIEVABLE_FIELDS,
    vectorizer=VectorizerSpec(kind="azure_openai", model=EMBED_DEPLOYMENT, dimensions=EMBED_DIMENSIONS, endpoint=AOAI_ENDPOINT),
    filters=FilterTuning(exact_max_rows=20_000, min_selectivity=0.01, max_nprobe_boost=8.0, post_filter_overfetch=5),
)
profile.save(PROFILE_PATH)
print(profile.to_json())
'''), code('''
# Lakehouse: build the BM25 keyword index (Delta tables <src>_veckw_terms / _docs / _state)
if STORE == "lakehouse":
    kw = KeywordIndex(spark, store, TEXT_FIELDS)
    print(kw.build())
else:
    print("Eventhouse: no keyword index to build (KQL term index is used).")
'''), md("""
## Keep it fresh
Schedule `KeywordIndex(spark, store, TEXT_FIELDS).refresh()` next to the root package's `maintain()` notebook
(same change mode: CDF, change column or anti-join). Rows not yet in the keyword index are simply not found by the
keyword half of a hybrid query until the next refresh; the vector half still finds them through the freshness tail.
"""), code('''
# if STORE == "lakehouse": print(KeywordIndex(spark, store, TEXT_FIELDS).refresh())
''')])

NB["02_filtered_search"] = nb([md("""
# 02 · Filtered vector search (preview)
OData-style filters (as in Azure AI Search `$filter`) or the `field(...)` builder, with three modes:
* **preFilter** (default): filter inside the probed lists; nprobe widens for selective filters; tiny filtered sets go exact.
* **postFilter**: approximate top k×overfetch first, then filter (fast for broad filters, may return fewer than k).
* **strictPostFilter**: filter only the final top k (cheapest, fewest results).
"""), *INSTALL, PARAMS, TRUST, OPEN, code('''
r = client.search(
    vector_queries=[VectorQuery(text="how do I reset my password", k_nearest=50)],
    filter="category eq 'support' and year ge 2024",
    top=10, select=["title", "category", "year"], include_total_count=True, debug=True)
print("matching rows:", r.total_count)
print(r.debug["vector_queries"])          # strategy, nprobe, selectivity, rows scanned
display(r.results)
'''), code('''
# Same filter with the builder (safe to build from user input: values are escaped)
flt = (field("category") == "support") & (field("year") >= 2024) & ~field("region").isin(["test"])
for mode in ["preFilter", "postFilter", "strictPostFilter"]:
    r = client.search(vector_queries=[VectorQuery(text="password reset")], filter=flt, filter_mode=mode, top=10, debug=True)
    print(f"{mode:17s} returned={len(r):2d}  {r.debug['vector_queries'][0]['strategy']}  {r.debug['stages']['total_ms']} ms")
'''), code('''
# Thresholds and paging
page2 = client.search(vector_queries=[VectorQuery(text="password reset", min_score=0.35)], top=10, skip=10, select=["title"])
display(page2.results)
''')])

NB["03_hybrid_search"] = nb([md("""
# 03 · Hybrid search: BM25 + vector with RRF (preview)
Keyword search catches exact names, codes and rare words that embeddings blur; vectors catch meaning.
Results are fused with Reciprocal Rank Fusion (k=60, like AI Search). `weight` on each list tilts the blend.
"""), *INSTALL, PARAMS, TRUST, OPEN, code('''
q = "error E1047 when syncing invoices"
hy = client.search(search=q, vector_queries=[VectorQuery(text=q, k_nearest=50, weight=1.0)],
                   text_weight=1.0, top=10, select=["title"], debug=True)
print(hy.debug["scoring"], hy.debug["keyword"], hy.debug["stages"])
display(hy.results)          # score (RRF), vector0_score/rank, text_score/rank
'''), code('''
# Compare: vector only vs keyword only vs hybrid
for name, req in {
    "vector": SearchRequest(vector_queries=[VectorQuery(text=q)], top=10),
    "keyword": SearchRequest(search=q, top=10),
    "hybrid": SearchRequest(search=q, vector_queries=[VectorQuery(text=q)], top=10),
}.items():
    print(f"{name:8s}", client.search(req).ids())
'''), code('''
# Multi-vector: two phrasings (or two vector columns indexed separately), weighted
mv = client.search(vector_queries=[VectorQuery(text=q, weight=2.0, name="question"),
                                   VectorQuery(text="invoice synchronisation failure", name="paraphrase")],
                   search=q, top=10)
display(mv.results)
''')])

NB["04_rerank"] = nb([md("""
# 04 · Semantic reranking (preview)
A second stage re-orders the top 50 fused results with a model that reads the query and each passage —
the role of AI Search's semantic ranker. Scores are 0–4 for the LLM reranker (like `@search.rerankerScore`).
Options: `AzureOpenAIChatReranker` (Foundry / Azure OpenAI chat deployment), `CrossEncoderReranker`
(local sentence-transformers model on the driver), or `CallableReranker` (your own function).
"""), *INSTALL, PARAMS, TRUST, OPEN, code('''
assert client.reranker is not None, "set RERANK_DEPLOYMENT in the parameters cell"
q = "can I carry forward unused annual leave"
r = client.search(search=q, vector_queries=[VectorQuery(text=q)], rerank=True, top=5,
                  min_reranker_score=2.0, select=["title", CONTENT_FIELD], debug=True)
print(r.debug["rerank"], r.debug["stages"])
display(r.results[["id", "rank", "reranker_score", "score", "title"]])
'''), code('''
# Local cross-encoder alternative (needs: %pip install sentence-transformers)
# from fabric_search._notebook import CrossEncoderReranker
# client.reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
''')])

NB["05_validation"] = nb([md("""
# 05 · Validation (preview)
1. **Filtered recall**: for representative filters, recall@k of each filter mode against exact filtered search,
   plus latency and the share of queries that returned fewer than k results. Use it to set `FilterTuning`.
2. **Relevance** (optional, needs labelled queries): recall@k, MRR, nDCG@k for vector, keyword, hybrid and
   hybrid + rerank — evidence for which mode to enable for your data.
"""), *INSTALL, PARAMS, TRUST, OPEN, code('''
import numpy as np
from fabric_search._notebook.validation import filtered_recall, relevance_report

# sample query vectors from the corpus itself (no embedding cost)
ids, raw = store.sample_source(50)
FILTERS = ["category eq 'support'", "year ge 2025", "category eq 'support' and region eq 'emea'"]   # edit: your real filters
rep = filtered_recall(client, raw, FILTERS, k=10)
display(rep)
'''), md("""
**Reading the table.** preFilter should hold recall close to the unfiltered index. If a common filter shows
`ivf-prefilter` with low recall, raise `max_nprobe_boost` or `exact_max_rows`; if p95 latency is high on broad
filters, try `postFilter` for that workload. `short_result_rate` > 0 means users would see fewer than k results.
"""), code('''
# Optional: labelled queries -> relevance by retrieval mode
LABELLED = [
    # {"text": "how do I reset my password", "relevant": ["doc-17", "doc-204"]},
]
if LABELLED:
    display(relevance_report(client, LABELLED, k=10, with_rerank=client.reranker is not None))
''')])

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, book in NB.items():
        with open(os.path.join(OUT, name + ".ipynb"), "w", encoding="utf-8") as f:
            json.dump(book, f, indent=1)
        print("wrote", name)
