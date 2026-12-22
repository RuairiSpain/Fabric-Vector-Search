# 6. Validation and tuning

Notebook **05_validation** runs two reports.

## 6.1 `filtered_recall(client, query_vectors, filters, k=10)`

For each filter and each mode, the report shows:

| Column | Meaning |
|---|---|
| `recall@k` | Overlap with exact filtered search (`VectorQuery(exhaustive=True)`) |
| `short_result_rate` | Share of queries that returned fewer than k results while at least k rows pass the filter |
| `p50_ms`, `p95_ms` | End-to-end latency |
| `strategy` | Most common planner choice (`ivf-prefilter`, `exact-filtered`, `postFilter`, …) |

**Acceptance targets** (suggested; adjust per product):
- preFilter recall@10 ≥ 0.95 on every production filter;
- `short_result_rate = 0` for preFilter;
- p95 within your latency budget.

| Symptom | Fix |
|---|---|
| preFilter recall < target with `ivf-prefilter` | Raise `max_nprobe_boost`, raise `exact_max_rows`, or query with `effort="accurate"` |
| preFilter p95 too high on broad filters | Use `postFilter` for that workload, or lower `max_nprobe_boost` |
| `exact-filtered` too slow (Lakehouse) | Lower `exact_max_rows`; partition or Z-order the source on the filter column |
| Root index recall itself is low | Fix that first: root notebook 05 and the re-index policy |

## 6.2 `relevance_report(client, labelled, k=10, with_rerank=False)`

`labelled` is a list of `{"text": …, "vector": optional, "relevant": [ids]}`. Thirty to a hundred real
queries labelled by a domain expert is enough to decide. The report gives recall@k, MRR and nDCG@k for:
- `vector`;
- `keyword`;
- `hybrid`;
- `hybrid+rerank`.

Turn on hybrid or rerank only where it wins.

## 6.3 Debug output

`debug=True` returns:
- the filter in canonical OData form;
- for each vector query: strategy, nprobe used, selectivity, filtered rows and rows scanned;
- keyword terms;
- the scoring method;
- rerank details;
- per-stage timings: vectorize, vector, keyword, rerank, fetch and total.

Log it from your app to see where time goes.
