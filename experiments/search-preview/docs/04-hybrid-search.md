# 4. Hybrid search (BM25 + vector, RRF)

## 4.1 Why

Embeddings blur exact tokens: error codes, SKUs, people's names, version numbers and rare jargon.
BM25 matches those tokens exactly but misses paraphrases. Hybrid search runs both and fuses the
**ranks**, so you get the best of each.

## 4.2 Scoring

- **BM25** uses the same idf and defaults as AI Search: `idf = ln(1 + (N − df + 0.5)/(df + 0.5))`,
  `k1 = 1.2`, `b = 0.75`. You can change these in the profile with `bm25_k1` and `bm25_b`.
- **RRF:** `score(d) = Σ weight_L / (60 + rank_L(d))`. Only ranks are compared, so cosine and BM25
  scales never need calibrating. The best possible fused score is `Σ weights / 61`, which is useful when
  you set `min_score` for hybrid queries (`fusion.max_rrf`).
- **Weights:** `VectorQuery.weight` and `SearchRequest.text_weight`. For example, `text_weight=2.0`
  favours exact matches for a catalogue search.
- **Candidate pools:** each vector query contributes `k_nearest` candidates (default 50) and the keyword
  side contributes `keyword_k` (default 50).

## 4.3 Tokenizer

The tokenizer:
- splits on Unicode words, keeping internal `-` and `'` (`sku-123`, `o'brien`);
- lower-cases every token;
- drops a short list of English stop words;
- does **not** stem.

The same tokenizer runs in the notebook and on Spark executors. Eventhouse extracts tokens with the
equivalent RE2 pattern `[\p{L}\p{N}]+(?:[-'][\p{L}\p{N}]+)*`.

## 4.4 Lakehouse keyword index

| Table | Columns | Notes |
|---|---|---|
| `<src>_veckw_terms` | term, id, tf | Sorted and Z-ordered by term, so a query reads only the files for its terms |
| `<src>_veckw_docs` | id, doc_len | Used for document-length normalisation |
| `<src>_veckw_state` | at, state (JSON) | N, average length, watermark, history |

```python
from fabric_vecsearch.preview.backends import KeywordIndex
kw = KeywordIndex(spark, store, ["title", "content"])
kw.build()      # full build
kw.refresh()    # partial: re-tokenise only changed ids (cdf | column | antijoin, as the vector index)
```

Note that `antijoin` mode detects new and deleted ids but **not in-place updates**. Use `cdf` or a change
column if text is edited.

## 4.5 Eventhouse

No index to build. Each keyword query:
1. counts `has` matches per term (term-index lookups) to get df;
2. reads N and the average document length (sampled, cached for `stats_ttl_seconds`);
3. computes BM25 on the rows matching `has_any(terms)`.

Kusto's term index tokenises a little differently from Python (it indexes terms of 3 or more characters),
so scores track the in-memory reference closely but not bit-for-bit.

## 4.6 Multi-vector queries

Use several `VectorQuery` objects in one request, for example:
- two vector columns indexed separately (title and body), each with its own backend; or
- two phrasings of one question.

Each query is a separate RRF list with its own `weight` and its own `name`, which labels its
`<name>_score` / `<name>_rank` columns.

## 4.7 When hybrid helps (and when it doesn't)

**Helps:**
- product and part catalogues;
- support tickets with error codes;
- legal and medical text with exact terms;
- short queries with names.

**Hurts or is neutral:** purely conversational queries over well-embedded prose. There, BM25 adds noise.

Measure it with `relevance_report` (notebook 05) before you switch it on for everyone.
