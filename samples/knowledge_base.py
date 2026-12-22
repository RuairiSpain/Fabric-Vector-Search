"""A knowledge base that plans searches and writes a cited answer. Runs offline with a stand-in chat model.

On Fabric, give the knowledge base a real model, chat_model=AzureOpenAIChatModel(endpoint=..., deployment=...), and
drop the arguments chat_model=, search_client_factory= and _connection= of the clients."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "tests")]
from test_sdk import FakeKusto, hashing_vectorizer, make_docs, make_index, overlap_reranker      # noqa: E402
from fabric_search import SearchClient                                                           # noqa: E402
from fabric_search.indexes import SearchIndexClient                                              # noqa: E402
from fabric_search.knowledgebases import KnowledgeBase, KnowledgeBaseClient, KnowledgeSource     # noqa: E402

ENDPOINT = "https://local.kusto.fabric.microsoft.com"


def stand_in_model(messages, json_mode=False, stream=False):
    if json_mode:
        first_round = "plan searches" in messages[-1]["content"]
        return json.dumps({"queries": ["alpha bravo", "charlie delta"] if first_round else []})
    answer = "The closest documents are about alpha and bravo [ref_id:0]."
    return iter(answer.split(" ")) if stream else answer


database = FakeKusto()                      # stands in for the KQL database that stores the definitions
database.registry.append({"kind": "index", "name": "docs", "definition": make_index().to_json(), "etag": "1", "deleted": False})
admin = SearchIndexClient(ENDPOINT, None, _connection=database)
admin.create_or_update_knowledge_source(KnowledgeSource(name="articles", index_name="docs"))
admin.create_or_update_knowledge_base(KnowledgeBase(
    name="kb", knowledge_sources=["articles"], reasoning_effort="medium", output_mode="answerSynthesis",
    answer_instructions="Answer in one sentence."))

search = SearchClient.from_documents(make_index(), make_docs()[0][:800], vectorizer=hashing_vectorizer,
                                     reranker=overlap_reranker)
client = KnowledgeBaseClient(ENDPOINT, "kb", None, _connection=database, chat_model=stand_in_model,
                             search_client_factory=lambda index_name: search)

for event in client.retrieve_stream("What do we know about alpha?"):
    if event["type"] == "references":
        print("sources:", [ref.key for ref in event["references"]][:5])
    elif event["type"] == "text":
        print(event["text"], end=" ", flush=True)
print()
