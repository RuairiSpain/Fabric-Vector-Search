# 1. Overview and parity map

`fabric_vecsearch.preview` adds Tier 1 query features to the e-means IVF index built by `fabric_vecindex`.
It changes nothing about how the index is built, re-indexed or kept fresh. It only adds ways to query it.

## Where it sits

```
           your notebook / pipeline / agent
                        │  SearchRequest
                        ▼
        ┌──────── SearchClient (preview) ─────────┐
        │ vectorize → retrieve → fuse → threshold │
        │        → rerank → page → select         │
        └───────┬───────────────┬─────────────────┘
       vector side         keyword side
   (IVF index of the     (BM25: Lakehouse Delta tables /
    root package)         Eventhouse term index)
        └──── Lakehouse (Spark) │ Eventhouse (KQL) │ Memory (NumPy) ────┘
```

## Parity map (Tier 1)

| Capability | Azure AI Search / Foundry IQ | Fabric built-in vector search | This preview |
|---|---|---|---|
| Filters on metadata | ✅ OData `filter` | Lakehouse: SQL `WHERE`; Eventhouse: KQL `where` | ✅ one syntax for both stores, allow-listed fields |
| Pre/post filter modes | ✅ | ➖ (you write the query yourself) | ✅ plus an adaptive planner |
| Similarity threshold | ✅ | ➖ manual | ✅ |
| top / skip / select / count | ✅ | ➖ manual | ✅ |
| Hybrid keyword + vector (RRF) | ✅ | ❌ | ✅ |
| Query-time vectorization | ✅ | ❌ (call the model yourself) | ✅ with a model-mismatch guard |
| Semantic reranking | ✅ (managed model) | ❌ | ✅ pluggable (bring your own model) |
| Multiple vector queries, weights | ✅ | ❌ | ✅ |

## Not in Tier 1 (see the root parity roadmap)

- Chunking and embedding pipelines, and parent/child collapse.
- Facets, and freshness or field scoring.
- Agentic retrieval and knowledge bases (Foundry IQ), LLM query planning and answer synthesis.
- Document-level security trimming, ACLs and Purview labels.
- MCP or agent tool wrappers.

Deliberately not replicated:
- language analyzers;
- synonyms;
- autocomplete and suggesters;
- managed indexers.

## When to use which

| Situation | Recommendation |
|---|---|
| Your data already lives in Fabric, you need filters plus vector search, and you don't want another service to run | **This preview** (with preFilter) |
| Queries mix exact identifiers (SKUs, error codes, names) with natural language | **Hybrid** (`search=` plus `vector_queries=`) |
| Top results are "about the right topic" but not the best answer | Add **rerank** over the top 50, then check with `relevance_report` |
| You need a managed SLA, language analyzers, security trimming, an agentic knowledge base or a public search endpoint | **Azure AI Search / Foundry IQ** |
| Fewer than about 50k rows | Exact search with filters is enough: `VectorQuery(exhaustive=True)`, or the root `search_exact` |
| Analytics-style similarity joins at scale | Root package, Spark jobs |
