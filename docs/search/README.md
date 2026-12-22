# Search guides

`fabric-search` runs vector, keyword and hybrid search over a Microsoft Fabric Eventhouse. The clients talk to
the Eventhouse directly; there is no search service to deploy.

| Guide | Contents |
|---|---|
| [0. Project overview](00-project-overview.md) | architecture, indexing and search examples, sequences and permission flow |
| [1. Getting started](01-getting-started.md) | install, create an index, build it, search |
| [2. Indexes and ingestion](02-indexes-and-ingestion.md) | fields, vector profiles, analyzers, data sources, skills, builds, vector index upkeep |
| [3. Queries](03-queries.md) | hybrid search, filters, facets, highlights, paging, Lucene syntax, suggestions |
| [4. Relevance](04-relevance.md) | rerankers, scoring profiles, captions, answers, rewrites, measuring quality |
| [5. Knowledge bases](05-knowledge-bases.md) | retrieval for agents: planning, cited answers, SharePoint and web sources |
| [6. Identity and security](06-identity-and-security.md) | agent identity, on-behalf-of, permission fields, row-level security, labels, encryption |
| [7. Foundry hosted agent](07-foundry-hosted-agent.md) | a complete agent that searches as itself or as the user |
| [8. Private network](08-private-network.md) | restricting the Eventhouse to your Foundry project |
| [9. Configuration](09-configuration.md) | indexes from existing tables, options, alias files, environment variables |
| [10. Lakehouse](10-lakehouse.md) | searching Lakehouse tables with Spark, delta-rs or an accelerated shortcut |
| [11. Performance](11-performance.md) | what a search costs, modelled latency, how to measure |
| [12. Feature matrix](12-feature-matrix.md) | every feature, where it runs, and the test that covers it |
| [13. Migration](13-migration.md) | from `fabric-vecindex`, `fabric-vecsearch-preview` and the Azure AI Search names |
| [14. SDK reference](14-sdk-reference.md) | supported clients, methods, models, options and environment variables |
| [15. Search parameters](15-search-parameters.md) | query controls, examples, and guidance on when to use them |

The guides in [docs/](../) describe the vector index itself: architecture, thresholds, operations and cost.
