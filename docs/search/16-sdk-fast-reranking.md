# 16. Dedicated rerankers: cutting the rerank part of latency (0.3.1a1)

Fabric has no built-in semantic ranker. Up to 0.3.0a1, `query_type="semantic"` called an LLM judge
(`kind="azureOpenAIChat"`) or a web API. On a hybrid query, the LLM judge is usually the largest part of
end-to-end latency: several hundred ms to over a second for 50 passages, against 60–140 ms for
retrieval at 1M–10M chunks (doc 10).

0.3.1a1 adds rerankers that run **inside the SDK process**, with no network call:

| Reranker | `kind=` | Where it runs | Quality | Latency for 50 passages | Status |
|---|---|---|---|---|---|
| `FeatureReranker` | `feature` | Pure Python, no dependencies | Good on keyword-heavy queries; learns from your labels | **~5 ms p50** for 200-word passages (measured, 1 vCPU sandbox) | Built and tested |
| `OnnxCrossEncoder` | `onnxCrossEncoder` | onnxruntime on CPU, int8 model | Close to the LLM judge on most query types | **Estimate**: ~40–120 ms (256 tokens); ~10–40 ms for 20 passages at 128 tokens | Built; tested with a fake session. Measure it with the sample. |
| `CascadeReranker` | `cascade` | Any of the above in stages | Same quality as the last stage on its survivors | Feature 50 → cross-encoder 20: **estimate** ~15–45 ms | Built and tested |
| `CachedReranker` | `cache_size=` on any kind | In memory (LRU + TTL) | Same as the reranker it wraps | **~0.3 ms** on a repeat query (measured) | Built and tested |
| LLM judge, parallel | `azureOpenAIChat` + `parallel_requests=` | Your Azure OpenAI deployment | Best | **Estimate**: roughly 40–60% of the single-call time with 5 calls | Built; tested with a fake transport |

Estimates are not measurements. Run `samples/sdk_fast_rerank.py` on the Fabric capacity or the App Service
plan that will host the SDK before you commit to a configuration.

## 16.1 Why these are faster

1. **No round trip.** The feature model and the cross-encoder score in-process. The LLM judge pays for
   network, queueing and reading about 15k prompt tokens on every query.
2. **Cascades.** Cheap stages prune, expensive stages see fewer passages: 50 → 20 → 5. Cross-encoder cost
   is linear in passages, so 20 passages cost 40% of 50.
3. **Shorter inputs.** `best_window()` keeps the densest run of query terms instead of the first N
   characters. A cross-encoder's cost grows faster than linearly with sequence length, so 128 tokens of
   the *right* text is about half the cost of 256 tokens with almost no quality loss.
4. **int8 models.** `quantize_cross_encoder(src, dst)` makes a dynamic-int8 ONNX copy, which is
   typically 2–3x faster on CPU.
5. **Early exit.** A cascade can stop before its expensive stages when the leader is clear
   (`early_exit_margin`).
6. **Score cache.** Keyed by normalised query and passage hash, so paging, retries and popular
   queries cost nothing, and an edited document misses automatically.
7. **Parallel LLM calls.** When you keep the LLM judge, `parallel_requests=5` splits 50 passages into 5
   concurrent calls of 10. Wall time then follows the slowest small call.

## 16.2 Configure it on the index (no code change in the app)

Before creating any SDK client or reference app that will execute semantic search, set
`FABRIC_VECSEARCH_ENABLE_PREVIEW=1` in trusted process startup.

```python
from fabric_vecsearch.preview.documents.indexes.models import (
    FabricRerankerParameters as R, SemanticConfiguration, SemanticField, SemanticPrioritizedFields)

fast = R(kind="cascade", window=50, cache_size=50_000, early_exit_margin=1.0, stages=[
    R(kind="feature", window=50),
    R(kind="onnxCrossEncoder", window=20, max_length=128, passage_words=90,
      model_path="/lakehouse/default/Files/models/minilm-l6/model_int8.onnx",
      tokenizer_path="/lakehouse/default/Files/models/minilm-l6/tokenizer.json"),
])
SemanticConfiguration(name="sem", fabric_reranker=fast, prioritized_fields=SemanticPrioritizedFields(
    title_field=SemanticField(field_name="title"), content_fields=[SemanticField(field_name="content")]))
```

Queries do not change: `query_type="semantic"`, `semantic_configuration_name="sem"`, and
`@search.reranker_score` stays on the 0–4 scale, so `rerankerThreshold`-style filters and answers keep
working.

**Retrieval window.** Semantic queries now retrieve `max(skip + top, window)` results before reranking.
This matches AI Search, which reranks the top 50 whatever `top` is. Before 0.3.1a1, `top=10` only
reranked 10.

With a trusted client-configured `reranker=` override, an invalid built-in window falls back to
50 passages, capped by the client's `max_window`. A selected built-in reranker still requires a
positive integer window.

### All parameters

| Parameter | Kinds | Default | Meaning |
|---|---|---|---|
| `window` | all | 50 | Passages this stage reads. Cascade windows must not grow. |
| `cache_size`, `cache_ttl_seconds` | all | off, 900 | Score cache. A non-feature cascade stage inherits the parent size if its own size is unset. Explicit `0` disables caching; negative sizes are invalid. |
| `parallel_requests` | `azureOpenAIChat`, `webApi` | 1 | Concurrent calls, each with an equal share of the passages. |
| `passage_words` | all model kinds | off (cross-encoder: 160) | Query-aware trimming before the model reads the passage. |
| `feature_weights` | `feature` | built-in | Weights learned with `FeatureReranker.fit()`. |
| `model_path`, `tokenizer_path` | `onnxCrossEncoder` | required | `.onnx` model and `tokenizer.json`. Lakehouse `Files/` paths work. |
| `max_length`, `batch_size`, `threads`, `temperature` | `onnxCrossEncoder` | 256, 32, all cores, 1.0 | Tokens per pair, pairs per run, intra-op threads, and the logit-to-0–4 scale. |
| `stages`, `early_exit_margin`, `early_exit_min` | `cascade` | –, off, 3.0 | Stage list, and the leader margin and minimum score that skip later stages. |

## 16.3 Or pass a reranker object in code

```python
from fabric_vecsearch.preview.documents import SearchClient
from fabric_vecsearch.preview.documents.rerankers import CachedReranker, CascadeReranker, FeatureReranker, OnnxCrossEncoder

ce = OnnxCrossEncoder("/lakehouse/default/Files/models/minilm-l6/model_int8.onnx",
                      "/lakehouse/default/Files/models/minilm-l6/tokenizer.json", max_length=128, passage_words=90)
client = SearchClient(endpoint, "docs", credential,
                      reranker=CascadeReranker([(FeatureReranker(), 50), (CachedReranker(ce), 20)]))
```

`get_debug_info()["rerank_ms"]` gives the total rerank time, and `["rerank_stages"]` gives each stage's
window and ms, plus `early_exit_after` when the cascade stopped early.

## 16.4 Getting a cross-encoder into the Lakehouse (one-off notebook)

1. Pick a model:
   - `cross-encoder/ms-marco-MiniLM-L6-v2`: English, small and fast.
   - `BAAI/bge-reranker-base` or `bge-reranker-v2-m3`: multilingual (Spanish included), slower.

   Check each model's licence before you ship it to customers.
2. Export it to ONNX, for example with `optimum-cli export onnx --model <name> <dir>`. Some model
   repos already include an `onnx/` folder.
3. Quantize:
   ```python
   from fabric_vecsearch.preview.documents.rerankers import quantize_cross_encoder
   quantize_cross_encoder("<dir>/model.onnx", "<dir>/model_int8.onnx")
   ```
4. Copy `model_int8.onnx` and `tokenizer.json` to `Files/models/<name>/` in the Lakehouse. Install the
   extra `fabric-vecsearch-preview[rerank]` (onnxruntime and tokenizers) in the environment.
5. Run the sample with `FVS_CE_MODEL` and `FVS_CE_TOKENIZER` set, and keep the configuration that meets
   your latency budget.

The model loads once per process and is shared by every query. Allow 0.3–1 s cold start on first use.

## 16.5 Training the feature reranker on your data

```python
from fabric_vecsearch.preview.documents.rerankers import FeatureReranker
fr = FeatureReranker()
weights = fr.fit([(query, passages, hits_or_None, labels_0_to_4), ...])   # judged queries
R(kind="feature", feature_weights=weights)                                 # store in the index
```

- **Features** (all 0–1):
  - `retrieval`: the min–max-normalised retrieval score within the window;
  - `coverage`: the idf-weighted share of query terms present;
  - `bm25`: BM25 within the window;
  - `phrase`: the share of the query's adjacent term pairs that appear adjacent;
  - `proximity`: present terms divided by the shortest span that holds them all;
  - `position`: how early the first match appears;
  - `density`: query-term density.
- **Training:** logistic regression on label/4 with L2. Use the same judged queries as
  `relevance_report` (doc 06). About 50 judged queries with 10–20 passages each is enough to move it
  clearly beyond the defaults.
- **Use it alone** when the LLM judge is too slow or too costly. **Use it as stage 1** of a cascade for
  most production cases.

## 16.6 Which to choose

| Situation | Choose |
|---|---|
| Hard p95 budget under ~150 ms end to end, no GPU | Cascade: feature 50 → int8 MiniLM 20 (128 tokens) + cache |
| Keyword-style queries (part numbers, names, codes) | `feature` alone, trained on your labels |
| Multilingual corpus (Spanish, Catalan, …) | Cascade with a bge-reranker-v2-m3 int8 stage at 10–20 passages |
| Best possible quality, latency less important (agentic retrieval, answers) | Cascade ending in the LLM judge at 5, or the LLM judge with `parallel_requests=5` |
| Data must not leave the workspace | `feature` or `onnxCrossEncoder`: no text is sent anywhere |
| Very repetitive traffic (FAQ, support portals) | Any of the above with `cache_size` |

Always confirm the choice with `relevance_report(..., with_rerank=True)` against the LLM judge on 50–100
judged queries. Keep the cheaper reranker where its nDCG@10 is within about 1–2 points.

## 16.7 Updated latency picture (hybrid + semantic, 8 nodes, page of 10, p50)

The figures below are **modelled**, not measured. They are doc 10's retrieval numbers plus the
reranker estimates above.

| Chunks | Retrieval | + LLM judge (50, single call) | + LLM, 5 parallel | + Cascade feature→MiniLM int8 | + Feature only |
|---|---|---|---|---|---|
| 1M | ~70 ms | ~600–1,300 ms | ~350–700 ms | **~90–120 ms** | ~75–80 ms |
| 10M | ~122 ms | ~650–1,350 ms | ~400–750 ms | **~140–170 ms** | ~130 ms |
| 300M | ~447 ms | ~1,000–1,700 ms | ~750–1,100 ms | **~470–500 ms** | ~455 ms |

The reranker only runs on the first page. Continuation pages re-use the ranked window, so they are
unchanged at about 29–43 ms.

## 16.8 Limits

- The cross-encoder and the parallel LLM figures are estimates until you measure them on your capacity.
  The fake-session tests check the plumbing (feeds, batching, scaling), not model quality.
- Running the cross-encoder on the Python thread pool is bound by CPU. Size the host for concurrent
  queries × threads per query, or set `threads` lower and run more workers.
- The feature reranker's stemmer is English (Porter). For other languages, train weights on that
  language: coverage and proximity still work on surface forms, so quality is lower but still useful.
- The planned Rust kernels (`experiments/performance`) could take the feature model to well under 1 ms.
  That work is not included here.
