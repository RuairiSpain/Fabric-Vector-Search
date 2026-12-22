# fabric-search

Vector, keyword and hybrid search for Microsoft Fabric. Your documents and their index stay in an Eventhouse (or a
Lakehouse) in your own workspace, and a Python client searches them. There is no search service to run.

[Website](https://ruairispain.github.io/Fabric-Vector-Search/) ·
[Getting started](docs/search/01-getting-started.md) ·
[Architecture diagram](docs/02-architecture.md#components)

> Version 1.0.0b1, beta. It is not a Microsoft product. The tests use a simulated Eventhouse, real Spark with Delta
> tables, and in-memory data; **it has not been run against live Fabric items yet**. Test it on your own workspace first.

```python
from azure.identity import DefaultAzureCredential
from fabric_search import SearchClient
from fabric_search.identity import trust_kusto_hosts

trust_kusto_hosts("xxxx.kusto.fabric.microsoft.com")
client = SearchClient("https://xxxx.kusto.fabric.microsoft.com", "support_articles_search",
                      DefaultAzureCredential(), database="VectorsDB")
for doc in client.search("how do I reset my password", filter="category eq 'account'", top=5):
    print(doc["@search.reranker_score"], doc["headline"])
```

## What it does

- **Search:** vector, keyword (BM25) and hybrid search, OData filters, facets, highlights, suggestions, Lucene syntax,
  analyzers and synonyms.
- **Relevance:** reranking with an in-process model, an ONNX cross-encoder or a chat model; scoring profiles, captions
  and answers.
- **Ingestion:** builds an index from a Lakehouse table, an Eventhouse table or files. It extracts, splits and embeds the
  text, runs your own Python skills, and embeds only what changed.
- **Knowledge bases:** plans searches for an agent and returns passages or a cited answer.
- **Permissions:** results limited to what a user may read, with the identity of a Foundry agent or of its user.
- **Vector index:** trained with e-means, kept up to date and retrained when your thresholds say so. An Eventhouse has no
  vector index of its own and otherwise compares every row.

## Start

1. Build the wheel: `python -m pip wheel --no-deps -w dist .` There is no published release yet.
2. Follow [Getting started](docs/search/01-getting-started.md).

| Package | Import | |
|---|---|---|
| `fabric-search` | `fabric_search` | the clients need only the standard library, and `azure-identity` for credentials |
| | `fabric_search.indexes` | create, build and secure indexes |
| | `fabric_search.knowledgebases` | knowledge bases |
| | `fabric_search.aio` | the same clients with async methods |
| | `fabric_search.indexing` | train vector indexes; needs NumPy, and Spark or delta-rs |

## Guides

- **[Search guides](docs/search/README.md):** indexes, queries, relevance, knowledge bases,
  [identity and security](docs/search/06-identity-and-security.md),
  [Foundry agents](docs/search/07-foundry-hosted-agent.md), [private network](docs/search/08-private-network.md),
  [feature matrix](docs/search/12-feature-matrix.md) and [migration from 0.x](docs/search/13-migration.md)
- **Vector index:** [when to use it](docs/01-when-to-use.md), [architecture](docs/02-architecture.md), quick starts for an
  [Eventhouse](docs/03-quickstart-eventhouse.md) and a [Lakehouse](docs/04-quickstart-lakehouse.md),
  [retraining thresholds](docs/05-reindex-policy-and-thresholds.md), [validation](docs/06-validation.md),
  [operations and cost](docs/07-operations-security-cost.md), [effort presets](docs/08-effort-presets-and-warm-start.md)
- **Lakehouse index without Spark:** [quick start](docs/04-quickstart-lakehouse.md#without-spark)
- **Examples:** [samples](samples) and [notebooks](notebooks)

## Repository

| Path | |
|---|---|
| `src/fabric_search` | the package |
| `notebooks` | vector index notebooks for Spark; `notebooks/python` without Spark; `notebooks/search` for search |
| `tests`, `tests_spark` | `python -m pytest tests`, and `python -m pytest tests_spark` with Spark and Delta |
| `tools`, `kql`, `benchmarks` | generators, the KQL of a vector index for review, benchmarks |
| `website` | the public website, built from `docs` |

## Licence and attribution

MIT. e-means: Bessa et al., *e-means: outperforming k-means (in one-tenth the epochs)*, arXiv:2611.09501, 2026; code in
`facebookresearch/faiss`, `contrib/e_means` (MIT).
