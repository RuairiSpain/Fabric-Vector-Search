# 5. Knowledge bases

A knowledge base answers a question from one or more sources. It is the call to give an agent as a tool.

```python
from fabric_search.indexes import SearchIndexClient
from fabric_search.knowledgebases import AzureOpenAIChatModel, KnowledgeBase, KnowledgeBaseClient, KnowledgeSource

indexes = SearchIndexClient(eventhouse, credential, database="VectorsDB")
indexes.create_or_update_knowledge_source(KnowledgeSource(
    name="policies", index_name="policies", description="HR and travel policies"))
indexes.create_or_update_knowledge_base(KnowledgeBase(
    name="support", knowledge_sources=["policies"], reasoning_effort="low", output_mode="answerSynthesis",
    chat_model=AzureOpenAIChatModel(endpoint="https://my-aoai.openai.azure.com", deployment="gpt-4.1-mini")))

client = KnowledgeBaseClient(eventhouse, "support", credential, database="VectorsDB")
result = client.retrieve("How long do I have to claim travel costs?")
print(result.text)                                              # "... within 30 days [ref_id:0]."
for ref in result.references:
    print(ref.id, ref.source_name, ref.title, ref.key or ref.url)
```

`retrieve` also takes a conversation: `[{"role": "user", "content": "..."}, ...]`.

| `reasoning_effort` | Steps | Model calls |
|---|---|---|
| `minimal` | searches every source for the question as it is, or for `queries=[...]` | 0 |
| `low` | the model plans up to 3 searches from the conversation | 1 |
| `medium` | up to 5 searches, then a second round for what is missing | 2 |

`output_mode="extractiveData"` returns the passages as JSON, and is what an agent with its own model needs.
`"answerSynthesis"` writes an answer that cites the passages, with one more model call. `retrieve_stream` yields the
references first and then the answer as it is written.

| Source `kind` | Searches | Needs |
|---|---|---|
| `searchIndex` | an index of the same database, hybrid with semantic ranking when the index supports it | `index_name` |
| `sharePoint` | SharePoint through Microsoft Graph, as the user | `user_assertion=` on the call and `on_behalf_of=` on the client |
| `web` | your function `web_search=fn(query, top)` | `allowed_domains` and `blocked_domains` limit the results |

To search files, create an index with a `oneLakeFiles`, `adlsGen2` or `azureBlob` data source and add it as a
`searchIndex` source.

The user of the request goes on each call, as for `search`: `client.retrieve(question, user_id=...)`. Every source
applies it. See [Identity and security](06-identity-and-security.md).

`filters={"policies": "country eq 'IE'"}` adds a filter per source, `reranker_threshold` leaves out weak passages and
`max_output_size` limits the text returned.
