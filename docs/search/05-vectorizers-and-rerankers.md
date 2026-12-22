# 5. Vectorizers and rerankers

Set `FABRIC_VECSEARCH_ENABLE_PREVIEW=1` before constructing the notebook client or documents SDK
client for query-time vectorization or reranking. Prepared raw vectors do not require opt-in.

## 5.1 Vectorizers (query text → vector)

| Class | Use |
|---|---|
| `AzureOpenAIVectorizer(endpoint, deployment, dimensions, token_provider=fabric_token_provider())` | Azure OpenAI or Foundry embedding deployments. Sends `dimensions` for text-embedding-3 models (shortened MRL embeddings). Retries 429 and 5xx responses, honouring `retry-after`. |
| `CallableVectorizer(fn, model, dimensions)` | Anything else: Fabric AI functions, SynapseML, a local model |
| `HashingVectorizer(d)` | Tests and demos only. Not semantic. |

**Model guard.** The profile stores `VectorizerSpec(model, dimensions)`. Creating a `SearchClient` fails
if the query vectorizer's model or dimensions differ, or if the dimensions do not match the index.
Querying with a different model returns plausible-looking but wrong neighbours, so this is a hard error.

**Authentication.**
- Recommended: `fabric_token_provider()`, which uses the notebook identity's Entra token for
  `https://cognitiveservices.azure.com`. Grant the workspace identity or the user *Cognitive Services
  OpenAI User* on the resource.
- `api_key=` also works. Read the key with `notebookutils.credentials.getSecret(<key vault>, <name>)`
  and never put keys in notebooks.

**Cost.** One embedding call per request (all `VectorQuery(text=…)` items are batched together). Cache
frequent queries in your app if needed.

## 5.2 Rerankers (top 50 → re-ordered)

> The client SDK (`fabric_vecsearch.preview.documents`) also has dedicated in-process rerankers: a
> feature model, an int8 ONNX cross-encoder, cascades and a score cache. See
> [doc 16](16-sdk-fast-reranking.md).


| Class | Scores | Where it runs | Notes |
|---|---|---|---|
| `AzureOpenAIChatReranker(endpoint, deployment, token_provider=…)` | 0–4 (like `@search.rerankerScore`) | Your Foundry / Azure OpenAI chat deployment | One call per query; passages truncated to `max_chars`; use a small, fast model |
| `CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")` | Model logits | Notebook driver (CPU) | `pip install sentence-transformers`; no data leaves the workspace |
| `CallableReranker(fn)` | Your own | Anywhere | Any `fn(query, docs) -> scores` |

**Behaviour:**
- The top `rerank_window` results (default 50) are re-ordered by `reranker_score`. Results beyond the
  window keep their order behind them, with `reranker_score = NaN`.
- `min_reranker_score` keeps only graded results at or above the threshold, as `rerankerThreshold` does
  in AI Search. A value of 2.0 means "at least partly relevant".
- **Query text:** the reranker uses `rerank_query`, else `search`, else the first `VectorQuery.text`.
- **Passage text:** the profile's `content_field`, else its first `text_fields` entry.

**Data handling.** The LLM reranker sends the query and passage text to your model deployment. Use it
only where your data policy allows that, or use the cross-encoder, which keeps everything in the
notebook.
