# 17. SearchTable: semantic search over an existing table in a few lines (0.4.0a1)

`fabric_vecsearch.preview.simple.SearchTable` is a high-level layer for an existing search table.
For supported-only queries, choose keyword mode and turn off semantic ranking. With the operator
setting `FABRIC_VECSEARCH_ENABLE_PREVIEW=1` before construction, hybrid text vectorization and
semantic ranking are also available with a compatible index and models.

```python
from fabric_vecsearch.preview.simple import SearchTable
from fabric_vecsearch.preview.documents.credentials import trust_kusto_hosts

trust_kusto_hosts("<approved-id>.<region>.kusto.fabric.microsoft.com")  # trusted startup code
st = SearchTable.open("support_articles", eventhouse="https://<approved-id>.<region>.kusto.fabric.microsoft.com",
                      database="VectorsDB")
for hit in st.search("how do I reset my password", mode="keyword", semantic=False, filter="category eq 'account'"):
    print(hit["score"], hit["headline"], hit["url"])
```

The combined `build()`/`refresh()` workflow needs preview opt-in and an in-process LocalEngine
target; it cannot replace documents in direct Eventhouse. See the [offline sample](../samples/simple_search_table.py).

## What you choose, and what is chosen for you

| You give | Meaning |
|---|---|
| `table` | Source table: a Lakehouse Delta table by default, or a KQL table with `{"source": {"type": "eventhouse"}}` |
| `key` | Unique row id column |
| `text` | The text column that is embedded and searched |
| `title` (optional) | Title column: searched, returned, and read first by the reranker |
| `filters` (optional) | Columns for `filter=` (OData), facets and sorting. Types are read from the table. |
| `columns` (optional) | Columns returned with each hit but not searched |
| `searchable` (optional) | Extra text columns searched by keyword but not embedded |
| `eventhouse`, `database` | Where the search index lives. Can also go in `options` or env `FVS_EVENTHOUSE` / `FVS_DATABASE`. |

**Generated names** (deterministic, so `refresh()` in a later session finds the same objects). For
table `support_articles`, key `article_id` and text `body`:

| Object | Name |
|---|---|
| Search index and its Eventhouse table | `support_articles_search` |
| Data source / skillset / indexer | `support_articles_search_source` / `_skills` / `_indexer` |
| Vector field | `body_vector` |
| Key field | `chunk_id` when chunking (with `article_id` as the parent key), else `article_id` |
| Other fields | Your column names. Characters other than letters, digits and `_` become `_`. Results map them back to your original names. |
| e-means sidecar tables | `support_articles_search_VecIndex_v<n>`, `_VecCentroids_v<n>`, `_VecState` |

`st.describe()` prints every name and the resolved options.

## Options (JSON string, dict, or path to a `.json` file)

Only include what you want to change. Unknown keys are rejected with a suggestion, for example
"did you mean 'chunking.max_chars'?".

| Option | Default | Meaning |
|---|---|---|
| `source.type` | `lakehouse` | `lakehouse` (Delta table through OneLake) or `eventhouse` (KQL table) |
| `source.workspace` | the notebook's workspace | Lakehouse workspace id or name |
| `source.lakehouse` | the notebook's default lakehouse | Lakehouse id or name |
| `source.change_column` | none | Column that increases when a row changes (modified time, version). With it, `refresh()` reads only newer rows. Without it, every run reads the table. |
| `source.delete_column` | none | Soft-delete flag column. Rows with `delete_marker` are removed from the index. |
| `source.delete_marker` | `"true"` | Value of `delete_column` that means deleted |
| `source.where` | none | Eventhouse only: a bounded scalar predicate over table columns. Supports comparisons, string comparisons, `and`/`or`/`not`, and literal lists for `in`, `has_any` and `has_all`. Only allowlisted built-in scalar calls such as `ago`, `now`, `isempty`, `tolower` and `todatetime` are accepted; user-defined calls and query fragments are not. The indexer also checks `container.query` against the source schema before pushing it down |
| `target.eventhouse` | – | Eventhouse query URI (same as `eventhouse=`) |
| `target.database` | – | KQL database (same as `database=`) |
| `target.index_name` | `<table>_search` | Custom index name: lowercase letters, digits and `_` |
| `target.index_suffix` | – | Second index on the same table: `summary` gives `<table>_summary_search`. `build()` refuses to reuse another index's name. |
| `embedding.endpoint` | env `FVS_AOAI_ENDPOINT` | Azure OpenAI or Foundry endpoint (Entra ID auth, no keys) |
| `embedding.deployment` | `text-embedding-3-small` | Embedding deployment |
| `embedding.model` | same as deployment | Model name. Queries must use the same model, and the SDK checks this. |
| `embedding.dimensions` | `1536` | Vector size. text-embedding-3 models can be shortened, for example to 512. |
| `embedding.reuse_unchanged` | `true` | Keep each chunk's vector, keyed by a hash of the model settings and the exact text. Rebuilds and re-reads send only changed text to the model. `false` embeds everything on every rebuild. |
| `chunking.enabled` | `true` | Split long text so each chunk gets its own vector. Hits are chunks and carry the parent key. |
| `chunking.max_chars` | `2000` | Chunk size in characters |
| `chunking.overlap` | `200` | Overlap between chunks |
| `vector.metric` | `cosine` | `cosine` (vectors L2-normalised for semantic similarity), `euclidean` or `dotProduct` |
| `vector.build_effort` | `balanced` | `fast`, `balanced` or `accurate`: e-means training effort (like `efConstruction`) |
| `vector.search_effort` | `balanced` | `fast`, `balanced` or `accurate`: clusters probed per query (like `efSearch`) |
| `vector.k` | `50` | Nearest neighbours fetched before fusion and reranking |
| `search.mode` | `hybrid` | `hybrid` (keyword + vector, RRF), `vector` or `keyword` |
| `search.top` | `10` | Hits returned by `search()` |
| `search.semantic` | `true` | Rerank the top results (0–4 `reranker_score`) |
| `search.select` | all fields except vectors | Columns returned |
| `search.collapse` | `true` | With chunking: one hit per source row (its best chunk). `false` returns every matching chunk. |
| `reranker.kind` | `feature` | `feature` (in-process, about 5 ms), `onnxCrossEncoder`, `azureOpenAIChat` or `webApi` (doc 16) |
| `reranker.window` | `50` | Results reranked |
| `reranker.cache_size` | `50000` | Reranker score cache entries (0 turns it off) |
| `reranker.model_path` | – | `onnxCrossEncoder`: `.onnx` file, for example in Lakehouse `Files/` |
| `reranker.tokenizer_path` | – | `onnxCrossEncoder`: `tokenizer.json` |
| `reranker.deployment` | – | `azureOpenAIChat`: chat deployment |
| `reranker.endpoint` | embedding endpoint | `azureOpenAIChat`: a different resource |
| `reranker.url` | – | `webApi`: scoring endpoint |
| `index.train` | `auto` | Train the e-means index when Spark is available (`auto`), always, or never. Until it is trained, searches use an exact scan. |
| `index.policy` | `auto` | Automatic re-index: `auto` (re-trains), `recommend` (logs only) or `off` |
| `index.mse_ratio_max` | `1.20` | Re-index when cluster fit has degraded by 20% |
| `index.new_rows_fraction_max` | `0.50` | Re-index when 50% of rows arrived after training |
| `index.recall_min` | `0.90` | Re-index when measured recall@10 drops below 0.90 |
| `index.imbalance_max` | `3.0` | Re-index when the largest cluster is 3x the mean |
| `index.max_index_age_days` | `30` | Re-index at least this often |
| `index.min_hours_between_reindex` | `12` | Cool-down between automatic re-indexes |
| `auth.mode` | `auto` | `auto` (notebook identity in Fabric, else DefaultAzureCredential), `notebook`, `managed_identity`, `service_principal` or `default` |
| `auth.client_id` | – | User-assigned managed identity or service principal |
| `auth.tenant_id` | – | Service principal tenant |
| `auth.client_secret_env` | – | **Name** of the environment variable that holds the secret. The secret itself is never put in options. |
| `auth.certificate_path` | – | Service principal certificate (preferred over a secret) |
| `types` | read from the table | Per-column type override, for example `{"published_at": "Edm.DateTimeOffset"}` |

Options can live in a file next to the notebook: `options="/lakehouse/default/Files/search/articles.json"`.

## Aliases: one file, short names (0.6.0a1)

Put each search table's settings in an alias file and refer to it by name everywhere:

```python
from fabric_vecsearch.preview.simple import SearchTable

st = SearchTable(alias="SupportArticles")          # alias for an existing, populated search table
st.search("how do I reset my password", mode="keyword", semantic=False)
SearchTable.aliases()                               # what the file defines
```

`fvs_aliases.jsonc`. Comments (`//`, `/* */`) and trailing commas are allowed in alias files and option
files. Starting points in `samples/aliases/`:

- `fvs_aliases.sample.jsonc`: a commented worked example (shared defaults, full, no-chunking, Eventhouse
  source and search-only aliases).
- `fvs_aliases.template.minimal.jsonc`: required settings only; the comments list every default.
- `fvs_aliases.template.full.jsonc`: every setting at its default with purpose, possible values and
  range. A test keeps it in step with `DEFAULT_OPTIONS`.

A short example:

```json
{
  "_defaults": {
    "eventhouse": "${FVS_EVENTHOUSE}",
    "database":   "${FVS_DATABASE:-VectorsDB}",
    "options":    {"embedding": {"endpoint": "${FVS_AOAI_ENDPOINT}"}}
  },
  "SupportArticles": {
    "description": "Help-centre articles",
    "table": "support_articles", "key": "article_id", "text": "body", "title": "headline",
    "filters": ["category", "product", "published_at"], "columns": ["url"],
    "options": {"source": {"change_column": "modified_at", "delete_column": "is_deleted"}}
  },
  "SupportArticlesReadOnly": {"table": "support_articles"}
}
```

| Rule | Detail |
|---|---|
| Where the file is found | `aliases_file=`, else env `FVS_ALIASES_FILE`, else `fvs_aliases.<FVS_ENV>.jsonc`/`.json`, then `fvs_aliases.jsonc`, `fvs_aliases.json`, `search_tables.jsonc` or `search_tables.json` in the working directory, `/lakehouse/default/Files` or `/lakehouse/default/Files/search`. If more than one candidate exists in a group, it is an error (a new file cannot silently replace a reviewed one). The file used is logged. |
| Settings per alias | `table`, `key`, `text`, `title`, `filters`, `columns`, `searchable`, `eventhouse`, `database`, `options`, `description`, `env_prefix`. Unknown settings are rejected with a "did you mean". |
| `_defaults` | Merged into every alias; `options` are deep-merged (the alias wins) |
| `${VAR}` / `${VAR:-default}` | Expanded from environment variables when the alias is used, so the same file works in dev, test and prod. A missing variable with no default is an error. |
| Short alias (`table` only) | Opens the definition `build()` saved (same as `SearchTable.open`). Good for apps that only search. |
| Explicit arguments | `SearchTable(alias="SupportArticles", options='{"search": {"top": 25}}')`: arguments override the alias; options deep-merge |
| Names | Alias lookup is case-insensitive; an unknown alias suggests the closest one. Two aliases that map to the same variable prefix (`product-faq` and `ProductFaq` → `FVS_PRODUCT_FAQ_`) are an error. |

Don't put secrets in the file. Use `auth.client_secret_env` (the name of an environment variable),
a certificate path, managed identity or the notebook identity. Keep the file in Lakehouse `Files/` or in
your Git repo next to the notebooks; `describe()["alias"]` shows which alias an object came from.

## Environment variables for deployments (0.7.0a1)

Keep one alias file in Git and give each environment (dev, test, prod) its own variables.
`samples/aliases/fvs.env.sample` lists every variable with its values and purpose.

**Precedence, lowest to highest:** built-in defaults < deployment variables `FVS_*` < alias file
`_defaults` < the alias < per-alias variables `FVS_<ALIAS>_*` < arguments in code.

One exception: the location variables `FVS_EVENTHOUSE`, `FVS_DATABASE`, `FVS_WORKSPACE` and
`FVS_LAKEHOUSE` beat the alias file, with a warning when the file says something else. An alias file
that hard-codes a dev Eventhouse therefore cannot quietly win in prod. Per-alias variables and code
arguments still beat them.

| Group | Variables |
|---|---|
| Environment | `FVS_ENV` (label saved with each index; also picks `fvs_aliases.<env>.jsonc` first), `FVS_ALIASES_FILE`, `FVS_ENV_FILE` (a `.env` file loaded on first use; variables already set win) |
| Where the index lives | `FVS_EVENTHOUSE`, `FVS_DATABASE`, `FVS_INDEX_SUFFIX` (only when environments share a database) |
| Source | `FVS_WORKSPACE`, `FVS_LAKEHOUSE` (when a job or app runs outside the workspace, or stages use different lakehouses) |
| Embeddings | `FVS_AOAI_ENDPOINT`, `FVS_EMBEDDING_DEPLOYMENT`, `FVS_EMBEDDING_MODEL`, `FVS_EMBEDDING_DIMENSIONS` |
| Index upkeep | `FVS_BUILD_EFFORT`, `FVS_SEARCH_EFFORT`, `FVS_INDEX_TRAIN`, `FVS_REINDEX_POLICY` |
| Reranker | `FVS_RERANKER_KIND`, `FVS_RERANKER_DEPLOYMENT`, `FVS_RERANKER_ENDPOINT`, `FVS_RERANKER_MODEL_PATH`, `FVS_RERANKER_TOKENIZER_PATH`, `FVS_RERANKER_URL` |
| Identity | `FVS_AUTH_MODE`, `FVS_CLIENT_ID`, `FVS_TENANT_ID`, `FVS_CLIENT_SECRET_ENV` (the *name* of the secret's variable), `FVS_CERTIFICATE_PATH`; `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_CLIENT_CERTIFICATE_PATH` are fallbacks |
| Per alias | `FVS_<ALIAS>_TABLE`, `_KEY`, `_TEXT`, `_TITLE`, `_FILTERS`, `_COLUMNS`, `_SEARCHABLE` (comma-separated), `_EVENTHOUSE`, `_DATABASE`, `_INDEX_NAME`, `_INDEX_SUFFIX`, `_CHANGE_COLUMN`, `_DELETE_COLUMN`, `_WHERE`, `_OPTIONS` (JSON). `<ALIAS>` is the alias in upper snake case (`SupportArticles` → `SUPPORT_ARTICLES`), or the alias's `env_prefix`. |

**A second index on the same table.** Give it its own alias and an index suffix, in the file
(`"options": {"target": {"index_suffix": "summary"}}`) or as `FVS_SUPPORT_ARTICLES_SUMMARY_INDEX_SUFFIX=summary`.
Its index, indexer, skillset and cache get their own names (`support_articles_summary_search…`). A
`build()` that would take over an index that belongs to another table, key, text column, source type,
source location (workspace and lakehouse, or Eventhouse and database) or environment (`FVS_ENV`) is
refused with this hint. A build also records a claim in the registry (kind `searchTableBuild`); if
another build of the same index started first and is still running, the later one stops with an
error. Claims expire after 4 hours.

**Loading the variables.** In a Fabric notebook, load a per-environment file from Lakehouse `Files/` in the
first cell (`load_env_file("/lakehouse/default/Files/search/fvs.prod.env")`) or set `FVS_ENV_FILE`.
An env file may set only `FVS_*` names (and `AZURE_CLIENT_ID` / `AZURE_TENANT_ID` when the code passes
`allow=[...]`). Proxy, TLS, interpreter and Azure secret variables are always refused, so whoever can
edit the file cannot redirect traffic or switch credentials. The whole file is checked before anything
is set. Comments go on their own line; quote a value that contains ` #`. Restrict write access to the
folder that holds env and alias files to the people who deploy.
Fabric deployment pipelines can then point each stage at its own file or lakehouse. In GitHub Actions,
Azure DevOps, App Service or Container Apps, set them as environment or app settings.

**Checking.** `SearchTable.check_environment(["SupportArticles"])` shows which variables are set, the
option each one sets, and any `FVS_` variable it doesn't recognise, with a "did you mean" (for example
`FVS_EVENTHOSE`). A variable with the wrong type (`FVS_EMBEDDING_DIMENSIONS=many`) is an error that names it.

**Endpoints are checked.** Values from variables, env files and alias files are checked before any
token or text is sent: `FVS_EVENTHOUSE` must match an exact hostname registered by the operator with
`credentials.trust_kusto_hosts()` in trusted startup code, independently of the target or alias
(see [authentication](09-sdk-authentication.md#direct-eventhouse-host-and-audience-binding)).
`FVS_AOAI_ENDPOINT` and
`FVS_RERANKER_ENDPOINT` must be Azure OpenAI / AI Services hosts (`*.openai.azure.com`,
`*.cognitiveservices.azure.com`, `*.services.ai.azure.com`); `FVS_RERANKER_URL` must be https. For a
gateway such as APIM, allow its host in code with
`fabric_vecsearch.preview.documents.credentials.trust_cognitive_hosts("gw.contoso.com")` for Azure AI.
There is no variable for host approval on purpose.

**Opened by name.** A search table opened with `open()` or a short alias uses its saved definition, so
deployment variables don't change a built index. Identity always comes from the caller's variables or
arguments.

## Using a search table that already exists (0.5.0a1)

For this facade workflow, a direct Eventhouse target is **search-only**. Open an already populated
table by its saved definition; direct Eventhouse `build()` and `refresh()` are unavailable even
with preview enabled. Manage changes to that target outside this facade workflow.
Semantic searches use the stored index's default semantic configuration unless you explicitly
pass `semantic_configuration_name`. Facade reranker settings do not replace the stored
configuration for direct Eventhouse searches.

```python
from fabric_vecsearch.preview.simple import SearchTable

st = SearchTable.open("support_articles",                 # source table name or index name
                      eventhouse=EVENTHOUSE, database="VectorsDB")   # or env FVS_EVENTHOUSE / FVS_DATABASE

hits = st.search("how do I reset my password", mode="keyword", semantic=False, filter="category eq 'account'")

SearchTable.list(eventhouse=EVENTHOUSE, database="VectorsDB")   # what search tables exist
```

### Build and refresh with an in-process target

The [working offline sample](../samples/simple_search_table.py) supplies a trusted
`fabric_engine_factory` that keeps the same `LocalEngine` for the table, plus synthetic data and
a stand-in registry. Run it from `experiments/search-preview` to see `build()` and `refresh()`:

```sh
FABRIC_VECSEARCH_ENABLE_PREVIEW=1 python samples/simple_search_table.py
```

`build()` saves the facade definition in the registry. A `LocalEngine` is process-local; saving
that definition does not persist its documents. The maintenance calls below assume the opted-in
local setup from the sample, not the direct Eventhouse client above.

| Task | Call | Cost |
|---|---|---|
| Search | `st.search(...)` / `st.search_iter(...)` | one query; uses the current vector index |
| Add new documents | write rows to the source table (append / merge, update `source.change_column`), then `st.refresh()` | embeds only the new or changed rows; new vectors join their nearest clusters |
| Remove documents | set `source.delete_column` to `source.delete_marker` on the row, then `st.refresh()` | no embedding |
| Retrain automatically | nothing: every `refresh()` checks the `index.*` thresholds | warm-started retrain only when a threshold is crossed |
| Retrain now | `st.reindex()` | clustering only, from vectors already stored; no Azure OpenAI calls |
| Rebuild (columns changed, recovery, fresh index) | full constructor + `build(rebuild=True)` | re-reads every row; with `embedding.reuse_unchanged` only changed text is embedded |
| Change embedding model or dimensions | full constructor + `build(rebuild=True)` | every chunk is embedded again (the old vectors don't match the new model) |
| Force a full re-embed | `build(reembed=True)` | switches to a fresh cache generation and embeds every chunk without dropping cache tables |

### Skipping embeddings for rows that haven't changed (0.5.0a1)

Each chunk sent to the embedding model is fingerprinted with SHA-256 over the skill, endpoint,
deployment, model, dimensions and the exact chunk text. Vectors are stored in
`<index>_embcache` (columns `h`, `v`, `at`) in the same KQL database. On every indexer run, including
`build(rebuild=True)` after a reset, the indexer looks up a batch of fingerprints in one query (50 rows
per batch, up to 500 fingerprints per query) and sends only the misses to the model. Identical chunks in
a batch are embedded once.

- **Why a content hash and not the row's modified time.** A row that hasn't changed still needs new
  vectors if the model or dimensions changed. The fingerprint includes those, so a model change misses
  every time and nothing stale is reused. An edited row that keeps some identical chunks reuses those.
- **Reports.** `build()` and `refresh()` return `embeddings_created` and `embeddings_reused`.
- **Cost of the cache.** One more KQL table holding one vector per distinct chunk, plus one lookup
  query per 50 rows. Dropping the table is safe: the next run embeds again and refills it.
- **`reindex()`** never embeds at all: it retrains the clusters from the vectors already in the index.

**Overrides when opening.** `open(name, options=...)` accepts the same JSON as the constructor, for this
session only. Search, reranker, `index.*` thresholds, `vector.k` and effort, `auth` and
`source.change_column` / `delete_column` / `where` can change. Options in `LOCKED_OPTIONS`
(`embedding`, `chunking`, `types`, `target`, `vector.metric`, `source.type`, `source.workspace`,
`source.lakehouse`) shape the stored index, so changing them raises an error that points to
`build(rebuild=True)`. Call `st.save()` to keep the overrides for every caller, for example new
re-index thresholds an admin agreed.

**Identity is never saved.** The saved definition holds no credentials or `auth` settings. Each caller
signs in its own way: the notebook identity by default, or `options='{"auth": {"mode":
"managed_identity", "client_id": "<uami>"}}'`, or pass `credential=` (for example an OBO credential).

**Not found?** `open()` raises `LookupError` with the closest name, or the list of saved search tables.
Search tables built with 0.4.0a1 have no saved definition yet: open them once with the full constructor
and call `save()` to register the definition. `delete()` removes the saved definition.

## Methods

| Call | Does |
|---|---|
| `build(rebuild=False, reembed=False)` | Creates or updates every definition, embeds rows and trains the vector index. `rebuild=True` re-reads every row and retrains, reusing eligible embeddings. `reembed=True` switches to a fresh cache generation. Requires opt-in and an in-process target. |
| `refresh()` | For an opted-in, in-process `LocalEngine` target, processes new or changed rows and soft deletions. With a configured vector manager it also checks the `index.*` maintenance thresholds. Unavailable on direct Eventhouse. |
| `search(query, top=, filter=, select=, mode=, semantic=, skip=)` | Returns a list of dicts: your columns plus `score` and `reranker_score`. Any other `azure.search.documents` keyword (`facets=`, `order_by=`, …) passes through. |
| `search_iter(...)` | Same, but lazy, for large `top`. |
| `SearchTable.open(name, eventhouse=, database=, options=, credential=)` | Reconnects to an existing search table by its source table or index name. Everything else comes from the saved definition. |
| `SearchTable(alias=, aliases_file=)` | Everything from the alias file (0.6.0a1) |
| `SearchTable.aliases(aliases_file=)` | The aliases the alias file defines |
| `SearchTable.check_environment(aliases)` | The `FVS_*` variables set, what each sets, and unrecognised names |
| `load_env_file(path, override=False, allow=())` | Loads a `.env` file into the environment (`FVS_*` names only, plus `allow=` from `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`) |
| `SearchTable.list(eventhouse=, database=)` | The saved search tables in a KQL database |
| `reindex()` | Retrains the e-means clusters now from the stored vectors. Nothing is re-read or re-embedded. |
| `save()` | Saves the definition (and any session overrides) so `open()` uses it. `build()` calls it. |
| `describe()` | Generated names, column-to-field mapping and resolved options |
| `delete(drop_index_table=False)` | Removes the generated definitions. Your source table is never touched. |
| `client`, `index_client`, `indexer_client` | The underlying AI Search-style clients, for anything advanced |

## Good to know

- **Permissions** for the identity:
  - read on the Lakehouse (workspace Viewer or above);
  - Database User on the KQL database (it creates the index tables) plus Database Ingestor;
  - *Cognitive Services OpenAI User* on the embedding resource.
- **Long text.** Keep chunking on unless every row is short (under about 2,000 characters). By default
  `search()` returns one hit per row (its best chunk); set `search.collapse` to `false` to get every chunk.
- **Training is separate from ingestion.** In the in-process workflow, without Spark or a configured
  vector manager, `build()` reports `vector_index: skipped` and search still works. A Spark session
  does not make direct Eventhouse eligible for facade `build()` or `refresh()`.
- **Changing the embedding model or dimensions** changes the vector field. Use a separately
  managed rebuild or a new index. `delete()` only removes definitions, and
  `drop_index_table=True` is refused in both profiles.
- **Where the definition lives.** In the SDK's registry table in the KQL database (kind `searchTable`,
  name = index name), with the package version and save time. Anyone with read access to the database
  can open it; there are no secrets in it.
- **Not run live yet.** The facade is tested end to end with an in-memory Eventhouse and local engine.
  Validate it on a real Lakehouse, Eventhouse and Azure OpenAI before production.
