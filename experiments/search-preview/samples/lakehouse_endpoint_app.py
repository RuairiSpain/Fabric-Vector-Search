"""Serve a LAKEHOUSE index to the SDK's endpoint mode with interactive latency.

Loads the source Delta table once and answers AI-Search-shaped REST calls. This loopback
sample is for one isolated trust domain: its shared API keys provide no caller, tenant or
resource isolation. Do not expose it as a shared service.
Clients: SearchClient("https://<app>", "docs", AzureKeyCredential(...) or a token credential + audience=).
"""
import hmac
import os

from fabric_vecsearch.preview.documents import LocalEngine
from fabric_vecsearch.preview.documents.indexes.models import SearchIndex
from fabric_vecsearch.preview.documents.server import SearchApp


def load_documents():
    """Read the source table from OneLake. Example with the deltalake package (delta-rs):
        from deltalake import DeltaTable
        dt = DeltaTable("abfss://<ws>@onelake.dfs.fabric.microsoft.com/<lakehouse>.Lakehouse/Tables/docs",
                        storage_options={"bearer_token": token, "use_fabric_endpoint": "true"})
        return dt.to_pandas().to_dict("records")
    """
    raise NotImplementedError("read your Lakehouse table here")


index = SearchIndex.from_json(__import__("json").load(open(os.environ.get("INDEX_JSON", "index.json"))))
engine = LocalEngine(index, load_documents(), nprobe=int(os.environ.get("NPROBE", "16")))
_query_key = os.environ["SEARCH_API_KEY"].encode()
_admin_key = os.environ.get("SEARCH_ADMIN_KEY", "").encode()


def _key_is(env, expected: bytes) -> bool:
    return bool(expected) and hmac.compare_digest(env.get("HTTP_API_KEY", "").encode(), expected)


app = SearchApp({index.name: engine},
                isolated_trusted=True,
                authorize=lambda env: _key_is(env, _query_key) or _key_is(env, _admin_key),
                authorize_write=lambda env: _key_is(env, _admin_key))

if __name__ == "__main__":
    from wsgiref.simple_server import make_server
    make_server("127.0.0.1", int(os.environ.get("PORT", "8080")), app).serve_forever()
