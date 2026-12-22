"""SearchTable: semantic search over an existing table with minimal code.

Runs locally with no services (in-memory Eventhouse stand-in, local engine, hashing embedder):
    FABRIC_VECSEARCH_ENABLE_PREVIEW=1 python samples/simple_search_table.py

Direct Eventhouse does not support build or refresh, even with opt-in. For an already populated
search table, use SearchTable.open() with appropriate operator trust configuration.
"""
import json
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
warnings.filterwarnings("ignore", category=UserWarning)

from test_simple import FakeManager, no_tables, rows  # noqa: E402  (demo stand-ins only)
from test_sdk import DIM, FakeKusto, hashing_vectorizer  # noqa: E402
from fabric_vecsearch.preview.documents._engine import LocalEngine  # noqa: E402
from fabric_vecsearch.preview.documents.indexes._embed_cache import MemoryEmbeddingCache  # noqa: E402
from fabric_vecsearch.preview.simple import SearchTable  # noqa: E402

DEMO_HOOKS = dict(fabric_connection=FakeKusto(no_tables), fabric_records=rows(long=True),
                  fabric_engine_factory=lambda idx, _e={}: _e.setdefault("e", LocalEngine(idx, [])),
                  fabric_embedder=lambda texts, skill: [hashing_vectorizer(t) for t in texts],
                  vectorizer=hashing_vectorizer, vector_manager=FakeManager(),
                  fabric_embedding_cache=MemoryEmbeddingCache())   # in Fabric: a KQL table next to the index

# ---------------------------------------------------------------- the part you write
st = SearchTable(
    "Support Articles", key="Article ID", text="body", title="headline",
    filters=["category", "year"], columns=["url"],
    eventhouse="https://demo.kusto.fabric.microsoft.com", database="VectorsDB",
    options=json.dumps({
        "embedding": {"endpoint": "https://demo.openai.azure.com", "dimensions": DIM},
        "source": {"change_column": "modified_at"},
        "chunking": {"max_chars": 300, "overlap": 30},
        "types": {"year": "Edm.Int32"},
    }),
    **DEMO_HOOKS)

print("names:", json.dumps(st.describe()["names"], indent=2))
print("build:", st.build()["indexer"])
for hit in st.search("reset password sign-in page", filter="year ge 2021", top=3):
    print(f"  {hit['reranker_score']:.2f}  {hit['Article ID']:<4} {hit['headline']:<20} {hit['url']}")
print("refresh:", st.refresh()["indexer"])
rb = st.build(rebuild=True)["indexer"]          # re-reads every row; unchanged text is not re-embedded
print(f"rebuild: rows re-read {rb['rows']}, embeddings created {rb['embeddings_created']}, reused {rb['embeddings_reused']}")

# ---------------------------------------------------------------- later: anywhere, by name only
again = SearchTable.open("Support Articles", eventhouse="https://demo.kusto.fabric.microsoft.com",
                         database="VectorsDB", options='{"search": {"top": 2}}', **DEMO_HOOKS)
print("opened:", again.table, "| key:", again.key, "| text:", again.text, "| filters:", again.filters)
print("saved search tables:", [t["name"] for t in SearchTable.list(eventhouse="https://demo.kusto.fabric.microsoft.com",
                                                                    database="VectorsDB", **DEMO_HOOKS)])
print("reindex:", again.reindex()["vector_index"]["status"])
