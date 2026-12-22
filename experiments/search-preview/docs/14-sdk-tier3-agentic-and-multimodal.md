# 14. Tier 3: answers, rewrites, speller, image queries and agentic retrieval

Set `FABRIC_VECSEARCH_ENABLE_PREVIEW=1` in trusted startup before creating the clients or
`SearchApp` for these examples. The flag does not supply model configuration, destination approval
or caller authorization. See the [runtime matrix](12-sdk-feature-matrix.md).

## Which model runs these features

Fabric has no built-in semantic model. The tier 3 features call a model that you choose, always
with the client's Entra ID credential (no keys):

| Feature | Model, in order of precedence |
|---|---|
| Reranking, answers, rewrites | `fabric_llm=` / `reranker=` callable on the client, else the semantic configuration's `FabricRerankerParameters(kind="azureOpenAIChat", resource_url, deployment_name)` |
| Knowledge base planning and synthesis | `fabric_llm=` on the retrieval client, else `KnowledgeBase(models=[KnowledgeBaseAzureOpenAIModel(azure_open_ai_parameters=...)])` |
| Image queries | the field's vectorizer: `AIServicesVisionVectorizer`, `AzureMachineLearningVectorizer` (Foundry catalogue models such as Cohere Embed) or `WebApiVectorizer`, else `image_vectorizer=` |

A `fabric_llm` callable has the signature
`fn(messages, *, json_mode=False, stream=False) -> str | Iterator[str]`. Use it to plug in any
model or a test double.

## Semantic answers and captions

```python
r = client.search("can I bring my dog", query_type="semantic", semantic_configuration_name="sem",
                  query_answer="extractive|count-3|threshold-0.6", query_caption="extractive|highlight-true")
for a in r.get_answers():
    print(a.key, a.score, a.text, a.highlights)
```

- **With a chat model:** the model returns the shortest span from the top 5 passages that answers
  the question. The span is checked to be a verbatim substring, so an answer cannot be invented.
- **Without a chat model:** answers are extractive, picked by sentence coverage combined with
  the reranker score.
- In both cases `threshold` filters low-confidence answers.

## Query rewrites

`query_rewrites="generative|count-3"` (needs `query_type="semantic"`, as in AI Search):

- The chat model writes up to N alternative phrasings.
- Each rewrite adds a BM25 leg and, for `VectorizableTextQuery`, a vector leg. All legs are fused
  with RRF in the same Eventhouse query.
- Rewrites are cached per query text.
- `get_debug_info()["query_rewrites"]` shows them.

## Speller

`query_speller="lexicon"` corrects words that are not in the index vocabulary:

- **Vocabulary:** document frequencies over a 20,000-row sample of retrievable searchable text in
  Eventhouse, rebuilt on each unprotected read.
- **Correction:** the most frequent word within edit distance 2.
- `get_debug_info()["speller"]` lists the corrections.

## Image queries (multimodal)

```python
VectorSearchProfile(name="img", algorithm_configuration_name="ivf", vectorizer_name="vision")
AIServicesVisionVectorizer(vectorizer_name="vision", ai_services_vision_parameters=AIServicesVisionParameters(
    resource_uri="https://<vision>.cognitiveservices.azure.com"))
client.search(None, vector_queries=[VectorizableImageUrlQuery(url="https://.../chair.jpg", k_nearest_neighbors=20)])
client.search(None, vector_queries=[VectorizableImageBinaryQuery(base64_image=b64, k_nearest_neighbors=20)])
```

- Text queries against the same field use `retrieval:vectorizeText`, so text-to-image search
  works.
- `AzureMachineLearningVectorizer` sends `{"images": [...], "input_type": "image"}` (Cohere Embed
  v3 / v4 format) and reads OpenAI- or Cohere-style responses.
- Built-in AML and Web API vectorizers require an exact HTTPS origin and audience approved in
  operator code for both text and image requests. For example, pass
  `fabric_allowed_vectorizer_destinations={"https://scoring.example.com": "https://ml.azure.com",
  "https://embedding.example.com": "api://embedding"}` to `SearchClient` (or `SearchApp` for
  server-side vectorization). The default AML audience still requires explicit approval. For a
  Web API without an SDK token, approve its exact origin with `None`. There are no wildcard rules
  or default approvals. Trusted vectorizer callbacks own their own authentication and egress.
- On `SearchApp`, pass `vectorizer_credential=` with a separate operator-owned token credential
  for token-authenticated vectorizers. The origin/audience approval is still required. This
  credential is used only for vectorization; it does not authenticate HTTP callers or access
  the backend. If omitted, the app does not substitute the caller's delegated assertion or the
  backend identity.

## Agentic retrieval (knowledge bases)

```python
kb_client = KnowledgeBaseRetrievalClient(eventhouse_uri, "support-kb", ManagedIdentityCredential(), database="VectorsDB",
                                         on_behalf_of=obo)
res = kb_client.retrieve(KnowledgeBaseRetrievalRequest(
    messages=[KnowledgeBaseMessage(role="user", content=[KnowledgeBaseMessageTextContent(text="How do I reset MFA?")])],
    retrieval_reasoning_effort="medium", output_mode="answerSynthesis"), query_source_authorization=user_token)
print(res.response[0].content[0].text)      # answer with [ref_id:N] citations
```

| Reasoning effort | What happens | Model calls |
|---|---|---|
| `minimal` | Intents, or the last user message, run as-is on every source in parallel | 0 |
| `low` | The model plans up to 3 self-contained sub-queries from the conversation | 1 |
| `medium` | Up to 5 sub-queries, then the model checks for gaps and may add 3 more (a second round) | 2 |

- **Output modes:**
  - `extractiveData` returns JSON passages, each with a `ref_id`.
  - `answerSynthesis` writes an answer that follows `answer_instructions` and cites `[ref_id:N]`.
- **Response:** `activity` records the planning, every search (with timings) and the synthesis.
- **Streaming:** `retrieve_stream()` yields `activity`, then `references`, then the
  `answer_delta` chunks (Azure OpenAI server-sent events), and finally `done` with the full
  response.

### Knowledge sources

| Source | How it is searched |
|---|---|
| `SearchIndexKnowledgeSource` | Hybrid + semantic search on a Fabric index |
| `IndexedOneLakeKnowledgeSource`, `AzureBlobKnowledgeSource` | `create_or_update_knowledge_source` generates `<name>-index`, `-datasource`, `-skillset` (chunking + embeddings + projections) and `-indexer`; run the indexer, then it is searched like an index |
| `RemoteSharePointKnowledgeSource` | Live Microsoft Graph search (`/search/query`, driveItem + listItem) **as the user** via OBO, so SharePoint permissions trim the results; needs `query_source_authorization` |
| `WebKnowledgeSource` | Your search function (`fabric_web_search=fn(query, top)`), filtered by `allowed_domains` / `blocked_domains` |

## MCP endpoint

`SearchApp(engines, knowledge_bases={"support-kb": kb_client}, resolve_principal=verify,
authorize_resource=check)` serves the Model Context Protocol on `POST /knowledgebases/support-kb/mcp`.
See the [shared hosting contract](11-sdk-lakehouse-endpoint.md).

- **Methods:** `initialize`, `tools/list`, `tools/call` (tool `knowledge_base_retrieve` with
  `queries`) and `ping`.
- **Identity:** in shared mode only the verified integration's assertion flows into retrieval.
  Granting access to the knowledge base must cover its sources, unless those sources are
  independently authorized. A delegated Eventhouse `SearchApp` does not host knowledge bases.
- **REST:** `POST /knowledgebases/{name}/retrieve` mirrors the AI Search retrieve call.

## Cost and latency guide

| Feature | Extra latency (typical) | Extra cost |
|---|---|---|
| Captions, extractive answers | < 5 ms (client side) | none |
| LLM answers | 300–1,500 ms | 1 chat call per query |
| Query rewrites | 300–1,000 ms (cached afterwards) | 1 chat call per new query + embeddings |
| Speller | Builds a vocabulary on unprotected reads only | One sample query for Eventhouse |
| Planning low / medium | 0.4–1.5 s / 1–3 s | 1 / 2 chat calls |
| Answer synthesis | 1–4 s (stream it) | 1 chat call |
