"""Index a Lakehouse table in an Eventhouse and search it. Run it in a Fabric notebook, or anywhere with access.

    EVENTHOUSE_HOST=xxxx.kusto.fabric.microsoft.com AOAI_ENDPOINT=https://<name>.openai.azure.com \\
        python samples/quickstart.py
"""
import os

from azure.identity import DefaultAzureCredential

from fabric_search.identity import trust_kusto_hosts
from fabric_search.indexes import SearchIndexClient

HOST = os.environ["EVENTHOUSE_HOST"]
trust_kusto_hosts(HOST)                     # your code decides which Eventhouses may receive its tokens

indexes = SearchIndexClient(f"https://{HOST}", DefaultAzureCredential(),
                            database=os.environ.get("EVENTHOUSE_DATABASE", "VectorsDB"))
index = indexes.create_index_from_table(
    "support_articles", key="article_id", text="body", title="headline", filters=["category", "published_at"],
    options={"source": {"workspace": "Support", "lakehouse": "SupportLake"},
             "embedding": {"endpoint": os.environ["AOAI_ENDPOINT"]}})

result = indexes.build_index(index.name)    # run this on a schedule; only changed text is embedded again
if result.status != "success":
    raise SystemExit(result.errors)
print(result.document_count, "documents,", result.embeddings_created, "new embeddings")

client = indexes.get_search_client(index.name)
results = client.search("how do I reset my password", filter="category eq 'account'", top=5, include_total_count=True)
for doc in results:
    print(doc["@search.reranker_score"], doc["headline"])
print("matches:", results.get_count())
