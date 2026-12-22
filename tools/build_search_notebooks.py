"""Generates the search notebooks in ../notebooks/search (nbformat 4, importable into Fabric).

    python tools/build_search_notebooks.py"""
import json
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks", "search")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s, tags=None):
    return {"cell_type": "code", "metadata": {"tags": tags} if tags else {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def nb(cells):
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"name": "synapse_pyspark", "display_name": "Synapse PySpark"},
                         "language_info": {"name": "python"}}}


INSTALL = [md("""
### Install
Recommended: add the `fabric_search` wheel to a Fabric Environment and attach it. For a quick trial, run the cell below.
"""), code("""
# %pip install /lakehouse/default/Files/wheels/fabric_search-1.0.0b1-py3-none-any.whl azure-kusto-data
""")]

EVENTHOUSE = code('''
# ---------------- parameters ----------------
EVENTHOUSE = "https://<eventhouse-query-host>.kusto.fabric.microsoft.com"
DATABASE = "VectorsDB"
SOURCE_TABLE = "support_articles"    # Delta table of the default lakehouse; it is only read
KEY = "article_id"
TEXT = "body"
TITLE = "headline"
FILTERS = ["category", "product", "published_at"]
AOAI_ENDPOINT = "https://<resource>.openai.azure.com"
''', tags=["parameters"])

CLIENT = code('''
from fabric_search.identity import trust_kusto_hosts
from fabric_search.indexes import SearchIndexClient

# Set by the owner of this notebook. Do not derive the host from a pipeline parameter.
trust_kusto_hosts("<eventhouse-query-host>.kusto.fabric.microsoft.com")

indexes = SearchIndexClient(EVENTHOUSE, database=DATABASE)      # uses the identity of the notebook
INDEX = f"{SOURCE_TABLE}_search"
''')

BOOKS = {}

BOOKS["01_create_and_build_index.ipynb"] = nb([md("""
# 01 · Create and build a search index
Creates an index over a Lakehouse table, embeds the text and trains the vector index. Schedule this notebook to pick up
changes: a build reads the whole table, embeds only new and changed text, and replaces the documents at once.
Guide: docs/search/01-getting-started.md. All options: docs/search/09-configuration.md.
"""), *INSTALL, EVENTHOUSE, CLIENT, code('''
index = indexes.create_index_from_table(SOURCE_TABLE, key=KEY, text=TEXT, title=TITLE, filters=FILTERS,
                                        options={"embedding": {"endpoint": AOAI_ENDPOINT}})
print([field.name for field in index.fields])
'''), code('''
result = indexes.build_index(INDEX)
print(result.status, "|", result.document_count, "documents |", result.embeddings_created, "new embeddings")
for message in [*result.errors, *result.warnings]:
    print(message)
if result.status != "success":
    raise RuntimeError("the build failed; searches still use the previous documents")
''')])

BOOKS["02_search.ipynb"] = nb([md("""
# 02 · Search
Hybrid search with filters, facets and reranking. Guides: docs/search/03-queries.md and 04-relevance.md.
"""), *INSTALL, EVENTHOUSE, CLIENT, code('''
import pandas as pd

client = indexes.get_search_client(INDEX)
results = client.search("how do I reset my password", top=10, include_total_count=True, facets=["category"])
display(pd.DataFrame(list(results)))
print("matches:", results.get_count(), "| facets:", results.get_facets())
'''), md("""
### Filters
OData filters. Use `odata()` for values that come from users: it escapes them.
"""), code('''
from fabric_search import odata

category = "billing"
flt = odata("category eq {category} and published_at ge 2025-01-01T00:00:00Z", category=category)
display(pd.DataFrame(list(client.search("refund", filter=flt, top=5))))
'''), md("### Vector, keyword and hybrid search side by side"), code('''
question = "error E1047 when syncing invoices"
for mode in ("vector", "keyword", "hybrid"):
    print(f"{mode:8s}", [doc[KEY] for doc in client.search(question, mode=mode, top=5)])
'''), md("### Where the time goes"), code('''
results = client.search(question, top=10, debug=True)
list(results)
print(results.get_debug_info())
''')])

BOOKS["03_quality.ipynb"] = nb([md("""
# 03 · Measure quality
**A. Recall of filtered vector search** against exact search, for filters you use.
**B. Relevance** on questions with known answers: vector, keyword, hybrid and semantic ranking.
"""), *INSTALL, EVENTHOUSE, CLIENT, code('''
import pandas as pd
from fabric_search.indexing import filtered_recall, relevance_report

client = indexes.get_search_client(INDEX)
'''), md("## A · Recall"), code('''
FILTERS_TO_TEST = [None, "category eq 'billing'"]                       # edit: your own filters
manager = indexes.get_vector_index_manager(INDEX)
_, vectors = manager.store.sample_source(50)                            # stored vectors: no embedding cost
display(pd.DataFrame(filtered_recall(client, vectors, FILTERS_TO_TEST, k=10)))
'''), md("""
When recall is low for a filter you use often, build with `search_effort="accurate"` or pass
`VectorQuery(effort="accurate")`. `short_results` above 0 means that a search returned fewer rows than exist.
"""), md("## B · Relevance"), code('''
LABELLED = [
    # {"text": "how do I reset my password", "relevant": ["17", "204"]},      # keys of the right documents
]
if LABELLED:
    display(pd.DataFrame(relevance_report(client, LABELLED, k=10, semantic=True)))
''')])

BOOKS["04_lakehouse_search.ipynb"] = nb([md("""
# 04 · Search a Lakehouse table with Spark
The same `SearchClient` without an Eventhouse. Every search is a Spark job and takes seconds; use it for notebooks and
batch work. Run `01_full_index` of the `notebooks` folder first. Guide: docs/search/10-lakehouse.md.
"""), *INSTALL, code('''
# ---------------- parameters ----------------
SOURCE_TABLE = "docs"
ID_COLUMN = "id"
VECTOR_COLUMN = "embedding"
DIMENSIONS = 1536
TEXT_COLUMNS = ["title", "content"]
FILTERS = {"category": "Edm.String", "year": "Edm.Int32"}
''', tags=["parameters"]), code('''
from fabric_search import SearchClient, VectorQuery
from fabric_search.indexes import SearchableField, SearchIndex, SimpleField, VectorField, VectorSearchProfile
from fabric_search.indexing import KeywordIndex, SparkEngine, SparkLakehouseStore

store = SparkLakehouseStore(spark, SOURCE_TABLE, ID_COLUMN, VECTOR_COLUMN)
index = SearchIndex(name=SOURCE_TABLE, vector_profiles=[VectorSearchProfile()], fields=[
    SimpleField(name=ID_COLUMN, type="Edm.String", key=True),
    *[SearchableField(name=name) for name in TEXT_COLUMNS],
    *[SimpleField(name=name, type=kind, filterable=True, sortable=True) for name, kind in FILTERS.items()],
    VectorField(name=VECTOR_COLUMN, dimensions=DIMENSIONS)])
keywords = KeywordIndex(spark, store, index)
print(keywords.refresh())                    # builds the keyword index, then keeps it up to date: schedule this
client = SearchClient(None, SOURCE_TABLE, engine=SparkEngine(store, index, keywords), index_definition=index)
'''), code('''
import pandas as pd

_, vectors = store.sample_source(1)          # a stored vector as an example; use your embedding model
query = VectorQuery(vector=list(map(float, vectors[0])), k_nearest_neighbors=50)
display(pd.DataFrame(list(client.search("password reset", vector_queries=[query], filter="year ge 2024", top=10))))
''')])

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, book in BOOKS.items():
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump(book, f, indent=1)
    print("wrote", len(BOOKS), "notebooks")
