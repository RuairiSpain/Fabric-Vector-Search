"""Agentic retrieval with planning + answer synthesis + streaming, served over MCP.
Runs locally with a stand-in chat model; on Fabric give the knowledge base a real model:
    KnowledgeBase(..., models=[KnowledgeBaseAzureOpenAIModel(azure_open_ai_parameters=
        AzureOpenAIVectorizerParameters(resource_url=<aoai>, deployment_name="gpt-4.1-mini"))])
and drop fabric_llm=.

    FABRIC_VECSEARCH_ENABLE_PREVIEW=1 python samples/sdk_agentic_retrieval_mcp.py
"""
import json
import os
import sys

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "python"), os.path.join(os.path.dirname(__file__), "..", "tests"),
                os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")]
from test_sdk import FakeKusto, hashing_vectorizer, make_docs, make_index, overlap_reranker   # noqa: E402  (local stand-ins)
from fabric_vecsearch.preview.documents import LocalEngine, SearchClient                      # noqa: E402
from fabric_vecsearch.preview.documents.indexes import SearchIndexClient                      # noqa: E402
from fabric_vecsearch.preview.documents.knowledgebases import *                               # noqa: E402,F403


def stand_in_llm(messages, json_mode=False, stream=False):
    text = messages[-1]["content"]
    if "plan searches" in text:
        return json.dumps({"queries": ["alpha bravo", "charlie delta"]})
    if "If important parts" in text:
        return json.dumps({"queries": []})
    answer = "The closest documents are about alpha and bravo [ref_id:0]."
    return iter(answer.split(" ")) if stream else answer


registry = FakeKusto()       # stands in for the Eventhouse registry table
registry.registry.append({"kind": "index", "name": "docs", "definition": make_index().to_json(), "etag": "e", "deleted": False})
admin = SearchIndexClient("https://local.kusto.fabric.microsoft.com", None, fabric_connection=registry)
admin.create_or_update_knowledge_source(SearchIndexKnowledgeSource(
    name="docs-ks", search_index_parameters=SearchIndexKnowledgeSourceParameters(search_index_name="docs",
                                                                                 semantic_configuration_name="sem")))
admin.create_or_update_knowledge_base(KnowledgeBase(name="kb", knowledge_sources=[KnowledgeSourceReference(name="docs-ks")],
                                                    answer_instructions="Answer in one sentence."))
engine = LocalEngine(make_index(), make_docs()[0][:800])
kb = KnowledgeBaseRetrievalClient("https://local.kusto.fabric.microsoft.com", "kb", None, fabric_connection=registry,
                                  fabric_llm=stand_in_llm, fabric_search_client_factory=lambda n: SearchClient(
                                      "memory://", n, None, fabric_engine=engine, vectorizer=hashing_vectorizer,
                                      reranker=overlap_reranker))
req = KnowledgeBaseRetrievalRequest(messages=[KnowledgeBaseMessage(role="user", content=[
    KnowledgeBaseMessageTextContent(text="What do we know about alpha?")])], retrieval_reasoning_effort="medium",
    output_mode="answerSynthesis")
for event in kb.retrieve_stream(req):
    if event["type"] == "answer_delta":
        print(event["delta"], end=" ", flush=True)
    elif event["type"] == "activity":
        print("plan + searches:", [(a["type"], a.get("search")) for a in event["activity"]])
print()

# Serve it to agents over MCP (Copilot Studio, Foundry Agent Service, VS Code ...):
#   from fabric_vecsearch.preview.documents.server import SearchApp
#   # Loopback-only trusted demo; shared deployments need verified principal/resource callbacks.
#   app = SearchApp({"docs": engine}, knowledge_bases={"kb": kb}, isolated_trusted=True, allow_anonymous=True)
