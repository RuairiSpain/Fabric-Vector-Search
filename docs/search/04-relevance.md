# 4. Relevance

## Semantic ranking

`semantic=True` (or `query_type="semantic"`) reads the best 50 results again with a reranker and orders them by its
score, 0 to 4, returned as `@search.reranker_score`. The semantic configuration names the fields it reads:

```python
from fabric_search.indexes import RerankerOptions, SemanticConfiguration

SemanticConfiguration(title_field="title", content_fields=["content"], reranker=RerankerOptions(
    kind="cascade", window=50, cache_size=50_000, stages=[
        RerankerOptions(kind="feature", window=50),
        RerankerOptions(kind="onnxCrossEncoder", window=20, max_length=128, passage_words=90,
                        model_path="/lakehouse/default/Files/models/minilm-l6/model_int8.onnx",
                        tokenizer_path="/lakehouse/default/Files/models/minilm-l6/tokenizer.json")]))
```

| `kind` | Runs | Time for 50 passages | Choose it for |
|---|---|---|---|
| `feature` | in the process, no dependencies | about 5 ms (measured, 200-word passages, 1 CPU) | keyword-like queries, first stage of a cascade |
| `onnxCrossEncoder` | in the process, on CPU; `[rerank]` extra | 40 to 120 ms (estimate) | most text; data must not leave the process |
| `cascade` | each stage reads fewer results | 15 to 45 ms for feature 50, then cross-encoder 20 (estimate) | most production cases |
| `azureOpenAIChat` | your chat deployment | several hundred ms to over a second | best quality, or the last stage over 5 results |
| `webApi` | your endpoint: `{query, documents}` → `{scores}` | – | a model you host |

- `cache_size` keeps scores by query and passage text. `parallel_requests` splits calls to remote models.
  `passage_words` shortens each passage around the query words. `early_exit_margin` skips later stages when the
  first result is clearly ahead.
- In code, `SearchClient(..., reranker=...)` takes any object of `fabric_search.rerankers`, or a function
  `fn(query, passages) -> scores`.
- `get_debug_info()` shows `rerank_ms` and `rerank_stages`.

**A cross-encoder in the Lakehouse.** Export a model to ONNX (`optimum-cli export onnx --model
cross-encoder/ms-marco-MiniLM-L6-v2 out`), make it smaller with
`fabric_search.rerankers.quantize_cross_encoder("out/model.onnx", "out/model_int8.onnx")`, and copy the model and
`tokenizer.json` to the Lakehouse. `BAAI/bge-reranker-v2-m3` covers many languages and is slower. Check the licence.

**Training the feature model.** `FeatureReranker().fit(examples)` learns weights from judged queries,
`[(query, passages, None, labels 0 to 4), ...]`; store them with `RerankerOptions(kind="feature", feature_weights=...)`.
About 50 judged queries are enough to improve on the defaults. Its stemmer is English.

## Captions and answers

```python
results = client.search("can I bring my dog", query_type="semantic",
                        query_caption="extractive|highlight-true", query_answer="extractive|count-3|threshold-0.6")
for answer in results.get_answers():
    print(answer.score, answer.text)
```

A caption is the best passage of each result. An answer is a passage taken word for word from the first five
results. With a chat model on the semantic configuration (or `chat_model=` on the client) the model picks the
span, and the SDK checks that the document contains it.

## Query rewrites

`query_rewrites="generative|count-3"` asks the chat model for other phrasings and searches for them too, in the
same Eventhouse request. It needs `query_type="semantic"`. Rewrites of a text are cached.

## Scoring profiles

```python
from fabric_search.indexes import ScoringFunction, ScoringProfile

ScoringProfile(name="boost", text_weights={"title": 3}, functions=[
    ScoringFunction(kind="freshness", field_name="published", boost=2, boosting_duration="P30D"),
    ScoringFunction(kind="magnitude", field_name="rating", boost=3, boosting_range_start=1, boosting_range_end=5),
    ScoringFunction(kind="distance", field_name="location", boost=4, reference_point_parameter="here",
                    boosting_distance=10),
    ScoringFunction(kind="tag", field_name="tags", boost=5, tags_parameter="mine")])

client.search("hotel", scoring_profile="boost", scoring_parameters=["here--3.70,40.42", "mine-spa,pool"])
```

`text_weights` apply inside keyword scoring. Functions multiply the score of the best 200 results
(`scoring_window`), not of every match. `default_scoring_profile` on the index applies when a search names none.

## Measure it

```python
from fabric_search.indexing import filtered_recall, relevance_report

for row in filtered_recall(client, query_vectors, filters=[None, "category eq 'news'"], k=10):
    print(row["mode"], row["filter"], row["recall"], row["p95_ms"])

report = relevance_report(client, [{"text": "reset password", "relevant": ["12", "98"]}], k=10)
```

`filtered_recall` compares the approximate vector search with an exact one. `relevance_report` gives recall, MRR and
nDCG for vector, keyword and hybrid search, and with `semantic=True` for semantic ranking, on questions whose answers you
know. `relevant` holds document keys, or keys of source rows for an index that returns one result per row. Use 50 to 100 real
questions, and keep the cheapest configuration within one or two points of the best nDCG.
